use std::collections::HashMap;

/// Stores keyed values as an insertion-ordered table with O(1) lookup, rejecting duplicate keys.
#[derive(Debug)]
pub struct Table<V> {
    entries: Vec<(String, V)>,
    index: HashMap<String, usize>,
}

/// Rejects an insert whose key is already present, carrying the duplicate key.
#[derive(Debug, PartialEq, Eq)]
pub struct DuplicateKey(pub String);

impl<V> Default for Table<V> {
    fn default() -> Table<V> {
        Table {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }
}

impl<V> Table<V> {
    pub fn with_capacity(capacity: usize) -> Table<V> {
        Table {
            entries: Vec::with_capacity(capacity),
            index: HashMap::with_capacity(capacity),
        }
    }

    pub fn insert(&mut self, key: String, value: V) -> Result<(), DuplicateKey> {
        let is_duplicate_key = self.index.contains_key(&key);
        if is_duplicate_key {
            return Err(DuplicateKey(key));
        }
        let entry_index = self.entries.len();
        self.index.insert(key.clone(), entry_index);
        self.entries.push((key, value));
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&V> {
        self.index
            .get(key)
            .map(|&entry_index| &self.entries[entry_index].1)
    }

    /// Iterates entries in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &V)> {
        self.entries
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }

    /// Iterates values in insertion order.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_key, value)| value)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
