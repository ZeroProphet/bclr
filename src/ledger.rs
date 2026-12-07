//! Poison-resistant join-semilattice quarantine ledger.
//!
//! Basis: `JoinSemilattice`, `QuarantineCell<L>`, `QuarantineLedger<K, L>`.
//! Span: Monotonic convergence of external oracle labels with absorbing conflict isolation.

use alloc::collections::BTreeMap;
use core::num::NonZeroU64;

/// A commutative, associative, idempotent binary merge operation (`join`, written $\sqcup$).
///
/// Laws:
/// - Associativity: `a.join(&b).join(&c) == a.join(&b.join(&c))`
/// - Commutativity: `a.join(&b) == b.join(&a)`
/// - Idempotence: `a.join(&a) == a` (for label-state projection; counts saturate monotonically)
pub trait JoinSemilattice {
    /// Return the least upper bound of `self` and `other`.
    fn join(&self, other: &Self) -> Self;
}

/// Quarantine state for a single observed key.
///
/// Absence from [`QuarantineLedger`] represents the bottom element ($\bot$, unseen).
/// [`QuarantineCell::Conflicted`] is the absorbing top element ($\top$).
///
/// Invariant: two distinct labels for the same key always join to `Conflicted`,
/// and `Conflicted` is absorbing under [`JoinSemilattice::join`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuarantineCell<L> {
    /// All observations for this key agreed on `label`.
    Consistent {
        /// The agreed target label.
        label: L,
        /// Monotonic saturating count of corroborating observations.
        observations: NonZeroU64,
    },
    /// Conflicting labels were observed; this key is quarantined from recall and training.
    Conflicted,
}

impl<L> QuarantineCell<L> {
    /// Construct a single-observation consistent cell.
    pub const fn consistent(label: L) -> Self {
        Self::Consistent {
            label,
            observations: NonZeroU64::MIN,
        }
    }

    /// Return `true` when the cell is in the absorbing conflicted state.
    pub const fn is_conflicted(&self) -> bool {
        matches!(self, Self::Conflicted)
    }

    /// Return the consistent label if and only if the cell is not conflicted.
    pub const fn consistent_label(&self) -> Option<&L> {
        match self {
            Self::Consistent { label, .. } => Some(label),
            Self::Conflicted => None,
        }
    }
}

impl<L: PartialEq + Clone> JoinSemilattice for QuarantineCell<L> {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (
                Self::Consistent {
                    label: a,
                    observations: ca,
                },
                Self::Consistent {
                    label: b,
                    observations: cb,
                },
            ) if a == b => Self::Consistent {
                label: a.clone(),
                observations: ca.saturating_add(cb.get()),
            },
            _ => Self::Conflicted,
        }
    }
}

/// Pure key-indexed quarantine ledger preserving only poison-free supervision.
///
/// Invariant: `consistent_snapshot()` never yields any key whose cell is `Conflicted`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuarantineLedger<K, L> {
    cells: BTreeMap<K, QuarantineCell<L>>,
    unconsolidated_updates: usize,
}

impl<K, L> Default for QuarantineLedger<K, L> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, L> QuarantineLedger<K, L> {
    /// Create an empty ledger (every key starts at $\bot$).
    pub const fn new() -> Self {
        Self {
            cells: BTreeMap::new(),
            unconsolidated_updates: 0,
        }
    }

    /// Number of distinct keys ever observed (both consistent and conflicted).
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// Return `true` when no keys have been observed.
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Number of observations accepted since the last consolidation snapshot.
    pub const fn unconsolidated_updates(&self) -> usize {
        self.unconsolidated_updates
    }

    /// Mark pending updates as consolidated after a training snapshot is taken.
    pub fn mark_consolidated(&mut self) {
        self.unconsolidated_updates = 0;
    }

    /// Look up the raw quarantine cell for `key`.
    pub fn get(&self, key: &K) -> Option<&QuarantineCell<L>>
    where
        K: Ord,
    {
        self.cells.get(key)
    }

    /// Merge a new `(key, label)` observation via the canonical semilattice join.
    ///
    /// Returns a reference to the resulting [`QuarantineCell`].
    pub fn observe(&mut self, key: K, label: L) -> &QuarantineCell<L>
    where
        K: Ord,
        L: PartialEq + Clone,
    {
        let incoming = QuarantineCell::consistent(label);
        let merged = match self.cells.get(&key) {
            Some(existing) => existing.join(&incoming),
            None => incoming,
        };
        if !merged.is_conflicted() {
            self.unconsolidated_updates = self.unconsolidated_updates.saturating_add(1);
        }
        self.cells.entry(key).insert_entry(merged).into_mut()
    }

    /// Project only non-conflicted `(key, label)` entries for episodic recall and training.
    pub fn consistent_snapshot(&self) -> BTreeMap<K, L>
    where
        K: Ord + Clone,
        L: Clone,
    {
        let mut out = BTreeMap::new();
        for (k, cell) in &self.cells {
            if let Some(label) = cell.consistent_label() {
                out.insert(k.clone(), label.clone());
            }
        }
        out
    }

    /// Count of keys currently quarantined in [`QuarantineCell::Conflicted`].
    pub fn conflicted_count(&self) -> usize {
        self.cells.values().filter(|c| c.is_conflicted()).count()
    }
}
