//! Contiguous, owner-scoped staging. Acknowledged bytes and the cursor share a WAL commit.
use super::*;
use axum::{body::Bytes, http::HeaderMap};
use rusqlite::{OptionalExtension, params};

#[derive(serde::Serialize)]
pub(super) struct Cursor {
    offset: u32,
    sha256: String,
    total: u32,
}

pub(super) fn quota() -> ApiError {
    error(
        StatusCode::TOO_MANY_REQUESTS,
        "quota",
        "owner quota exceeded",
    )
}

fn conflict() -> ApiError {
    error(
        StatusCode::CONFLICT,
        "upload_conflict",
        "upload does not match committed bytes",
    )
}

fn invalid() -> ApiError {
    error(
        StatusCode::BAD_REQUEST,
        "invalid_upload",
        "invalid upload range or digest",
    )
}

pub(super) fn digest(headers: &HeaderMap) -> Result<&str, ApiError> {
    headers
        .get(SHA256_HEADER)
        .and_then(|h| h.to_str().ok())
        .filter(|s| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
        .ok_or_else(invalid)
}

fn cursor(store: &Store, owner: &str, id: Id) -> Result<Option<Cursor>, ApiError> {
    store
        .db
        .query_row(
            "SELECT offset,digest,total FROM uploads WHERE owner=?1 AND request=?2 AND expires>?3",
            params![owner, id.to_string(), now() as i64],
            |r| {
                Ok(Cursor {
                    offset: r.get(0)?,
                    sha256: r.get(1)?,
                    total: r.get(2)?,
                })
            },
        )
        .optional()
        .map_err(internal)
}

pub(super) async fn status(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    Path(id): Path<String>,
) -> Result<Json<Cursor>, ApiError> {
    cursor(&s.store(), &owner.0, id.parse().map_err(|_| not_found())?)?
        .map(Json)
        .ok_or_else(not_found)
}

pub(super) async fn discard(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    Path(id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let id: Id = id.parse().map_err(|_| not_found())?;
    s.store()
        .db
        .execute(
            "DELETE FROM uploads WHERE owner=?1 AND request=?2",
            params![owner.0, id.to_string()],
        )
        .map_err(internal)?;
    Ok(StatusCode::NO_CONTENT)
}

pub(super) async fn append(
    AppState(s): AppState<Arc<Service>>,
    Extension(Owner(owner, _)): Extension<Owner>,
    Path(id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Cursor>, ApiError> {
    let id: Id = id.parse().map_err(|_| invalid())?;
    let (range, total) = headers
        .get(header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("bytes "))
        .and_then(|v| v.split_once('/'))
        .ok_or_else(invalid)?;
    let (start, end) = range.split_once('-').ok_or_else(invalid)?;
    let parse = |n: &str| n.parse::<u32>().map_err(|_| invalid());
    let (start, end, total) = (parse(start)?, parse(end)?, parse(total)?);
    if total as usize > v2::MAX_FRAME
        || end >= total
        || start > end
        || body.len() != (end - start + 1) as usize
    {
        return Err(invalid());
    }
    let sha256 = digest(&headers)?.to_owned();
    tokio::task::spawn_blocking(move|| {
        let store=s.store();
        let tx=store.db.unchecked_transaction().map_err(internal)?;
        let key=id.to_string();
        let mut upload=match cursor(&store,&owner,id)? {
            Some(u) if u.sha256==sha256 && u.total==total=>u,
            None if start==0=>{
                if !store.has_room(&s.config,&owner,id,total as u64,false).map_err(internal)? {
                    return Err(quota());
                }
                tx.execute("INSERT OR REPLACE INTO uploads VALUES(?1,?2,?3,?4,0,?5)",
                    params![owner,key,sha256,total,(now()+s.config.result_ttl_seconds*1000) as i64]).map_err(internal)?;
                Cursor{offset:0,sha256,total}
            }
            _=>return Err(conflict())
        };
        if start==upload.offset {
            tx.execute("INSERT INTO chunks VALUES(?1,?2,?3,?4)",
                params![owner,key,start,body.as_ref()]).map_err(internal)?;
            upload.offset=end+1;
            tx.execute("UPDATE uploads SET offset=?3,expires=?4 WHERE owner=?1 AND request=?2",
                params![owner,key,upload.offset,(now()+s.config.result_ttl_seconds*1000) as i64]).map_err(internal)?;
        } else if start>upload.offset || !tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM chunks WHERE owner=?1 AND request=?2 AND start=?3 AND body=?4)",
            params![owner,key,start,body.as_ref()],|r|r.get::<_,bool>(0)).map_err(internal)? {
            return Err(conflict());
        }
        tx.commit().map_err(internal)?;
        Ok(Json(upload))
    }).await.map_err(internal)?
}

pub(super) fn complete(store: &Store, owner: &str, id: Id, sha: &str) -> Result<usize, ApiError> {
    let upload = cursor(store, owner, id)?.ok_or_else(not_found)?;
    if upload.offset != upload.total || upload.sha256 != sha {
        return Err(conflict());
    }
    Ok(upload.total as usize)
}

pub(super) async fn submit(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<Accepted>), ApiError> {
    let id: Id = id.parse().map_err(|_| invalid())?;
    let wake = s.clone();
    let admitted = tokio::task::spawn_blocking(move || {
        let sha = digest(&headers)?;
        let mut body;
        {
            let store = s.store();
            if let Some(previous) = store.previous(&owner.0, id, sha).map_err(internal)? {
                return Ok(previous);
            }
            body = Vec::with_capacity(complete(&store, &owner.0, id, sha)?);
            let mut stmt = store
                .db
                .prepare("SELECT body FROM chunks WHERE owner=?1 AND request=?2 ORDER BY start")
                .map_err(internal)?;
            let mut rows = stmt
                .query(params![owner.0, id.to_string()])
                .map_err(internal)?;
            while let Some(row) = rows.next().map_err(internal)? {
                body.extend_from_slice(
                    row.get_ref(0)
                        .map_err(internal)?
                        .as_blob()
                        .map_err(internal)?,
                );
            }
        }
        operations::admit(&s, &owner, &headers, body, Some(id))
    })
    .await
    .map_err(internal)??;
    admission(&wake, admitted)
}
