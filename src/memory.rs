//! Admission and high-water accounting for logical allocation sizes.

use std::{error::Error, fmt, sync::Mutex};

#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
pub struct Usage {
    pub live: u64,
    pub peak: u64,
}

pub struct Budget {
    limit: u64,
    usage: Mutex<Usage>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Exhausted {
    pub requested: u64,
    pub available: u64,
}

impl fmt::Display for Exhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "allocation budget exhausted: requested {} bytes, {} available",
            self.requested, self.available
        )
    }
}

impl Error for Exhausted {}

#[must_use = "dropping the reservation releases its bytes"]
pub struct Reservation<'a> {
    budget: &'a Budget,
    bytes: u64,
}

impl Budget {
    pub fn new(limit: u64) -> Self {
        Self {
            limit,
            usage: Mutex::new(Usage::default()),
        }
    }

    pub fn usage(&self) -> Usage {
        *self.usage.lock().unwrap()
    }

    pub fn reserve(&self, bytes: u64) -> Result<Reservation<'_>, Exhausted> {
        let mut usage = self.usage.lock().unwrap();
        let available = self.limit - usage.live;
        if bytes > available {
            return Err(Exhausted {
                requested: bytes,
                available,
            });
        }
        usage.live += bytes;
        usage.peak = usage.peak.max(usage.live);
        Ok(Reservation {
            budget: self,
            bytes,
        })
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.budget.usage.lock().unwrap().live -= self.bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_admission_and_release() {
        let budget = Budget::new(10);
        let first = budget.reserve(7).unwrap();
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    assert_eq!(
                        budget.reserve(4).err(),
                        Some(Exhausted {
                            requested: 4,
                            available: 3,
                        })
                    );
                    let _second = budget.reserve(3).unwrap();
                    assert_eq!(budget.usage(), Usage { live: 10, peak: 10 });
                })
                .join()
                .unwrap();
        });
        assert_eq!(budget.usage(), Usage { live: 7, peak: 10 });
        drop(first);
        assert_eq!(budget.usage(), Usage { live: 0, peak: 10 });
        assert!(budget.reserve(10).is_ok());
    }
}
