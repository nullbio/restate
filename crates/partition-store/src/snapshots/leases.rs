// Copyright (c) 2023 - 2025 Restate Software, Inc., Restate GmbH.
// All rights reserved.
//
// Use of this software is governed by the Business Source License
// included in the LICENSE file.
//
// As of the Change Date specified in that file, in accordance with
// the Business Source License, use of this software will be governed
// by the Apache License, Version 2.0.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use bytestring::ByteString;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use ulid::Ulid;

use restate_clock::{Clock, WallClock};
use restate_core::Metadata;
use restate_metadata_server::{MetadataStoreClient, ReadError, WriteError};
use restate_types::Version;
use restate_types::identifiers::PartitionId;
use restate_types::metadata::Precondition;
use restate_types::time::MillisSinceEpoch;
use restate_types::{GenerationalNodeId, Versioned, flexbuffers_storage_encode_decode};

/// Duration for which a snapshot operation lease is valid (5 minutes).
///
/// Clock skew assumption: Nodes in the cluster should have clocks synchronized within
/// `LEASE_SAFETY_MARGIN_MS` (1 minute). Larger clock skew could cause a node to believe
/// a lease has expired while the holder still considers it valid, leading to concurrent
/// operations. NTP synchronization typically provides sub-second accuracy, well within
/// this tolerance.
pub const LEASE_DURATION_MS: u64 = 300_000;

/// Minimum remaining lease time required to continue operations (1 minute).
/// Operations should complete before `expires_at - LEASE_SAFETY_MARGIN_MS`.
pub const LEASE_SAFETY_MARGIN_MS: u64 = 60_000;

/// Interval at which lease renewal should occur (2 minutes).
/// This should be well before lease expiry to ensure smooth operations.
pub const LEASE_RENEWAL_INTERVAL_MS: u64 = 120_000;

#[derive(Debug, thiserror::Error)]
pub enum LeaseError {
    #[error("Lease held by {holder} (lease_id: {lease_id}), expires in {remaining_millis}ms")]
    Held {
        holder: GenerationalNodeId,
        lease_id: Ulid,
        remaining_millis: u64,
    },
    #[error("Concurrent operation from same node (existing lease_id: {existing}, new: {new})")]
    ConcurrentSameNode { existing: Ulid, new: Ulid },
    #[error("Lease expired or taken over by another node")]
    LeaseExpired,
    #[error(transparent)]
    MetadataRead(#[from] ReadError),
    #[error(transparent)]
    MetadataWrite(#[from] WriteError),
}

fn lease_key(partition_id: PartitionId) -> ByteString {
    ByteString::from(format!("snapshot_lease_{}", partition_id))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SnapshotLeaseValue {
    pub holder: GenerationalNodeId,
    pub lease_id: Ulid,
    pub expires_at: MillisSinceEpoch,
    version: Version,
}

impl SnapshotLeaseValue {
    fn new(holder: GenerationalNodeId) -> Self {
        let now = WallClock.recent();
        let expires_at = MillisSinceEpoch::new(now.as_u64() + LEASE_DURATION_MS);
        Self {
            holder,
            lease_id: Ulid::new(),
            expires_at,
            version: Version::MIN,
        }
    }

    fn expired(holder: GenerationalNodeId, lease_id: Ulid) -> Self {
        Self {
            holder,
            lease_id,
            expires_at: MillisSinceEpoch::UNIX_EPOCH,
            version: Version::MIN,
        }
    }

    fn is_expired(&self) -> bool {
        WallClock.recent() >= self.expires_at
    }

    fn remaining_millis(&self) -> u64 {
        let now = WallClock.recent().as_u64();
        self.expires_at.as_u64().saturating_sub(now)
    }

    /// Update version for writing back to metadata store
    fn with_version(mut self, version: Version) -> Self {
        self.version = version;
        self
    }
}

impl Versioned for SnapshotLeaseValue {
    fn version(&self) -> Version {
        self.version
    }
}

flexbuffers_storage_encode_decode!(SnapshotLeaseValue);

/// Metadata-backed RAII lease which automatically releases when dropped
///
/// This is an enum to support both real distributed leases (via metadata store)
/// and no-op stubs for testing without cluster infrastructure.
pub enum SnapshotLeaseGuard {
    /// Real guard that coordinates via metadata store
    Real(RealLeaseGuard),
    /// No-op guard for testing (test-util gated)
    #[cfg(any(test, feature = "test-util"))]
    NoOp(NoOpLeaseGuard),
}

impl SnapshotLeaseGuard {
    pub fn partition_id(&self) -> PartitionId {
        match self {
            Self::Real(g) => g.partition_id,
            #[cfg(any(test, feature = "test-util"))]
            Self::NoOp(g) => g.partition_id,
        }
    }

    pub fn lease_id(&self) -> Ulid {
        match self {
            Self::Real(g) => g.lease_id,
            #[cfg(any(test, feature = "test-util"))]
            Self::NoOp(g) => g.lease_id,
        }
    }

    /// Check if lease is still valid within the safety margin
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Real(g) => g.is_valid(),
            #[cfg(any(test, feature = "test-util"))]
            Self::NoOp(g) => g.is_valid(),
        }
    }

    /// Check if lease has any remaining time (ignoring safety margin)
    pub fn is_not_expired(&self) -> bool {
        match self {
            Self::Real(g) => g.is_not_expired(),
            #[cfg(any(test, feature = "test-util"))]
            Self::NoOp(g) => g.is_not_expired(),
        }
    }

    /// Get remaining time until expiry
    pub fn remaining_time(&self) -> Duration {
        match self {
            Self::Real(g) => g.remaining_time(),
            #[cfg(any(test, feature = "test-util"))]
            Self::NoOp(g) => g.remaining_time(),
        }
    }

    /// Get the operation deadline (expires_at - safety margin)
    pub fn operation_deadline(&self) -> MillisSinceEpoch {
        match self {
            Self::Real(g) => g.operation_deadline(),
            #[cfg(any(test, feature = "test-util"))]
            Self::NoOp(g) => g.operation_deadline(),
        }
    }

    /// Explicitly release the lease (preferred over drop)
    pub async fn release(mut self) {
        match &mut self {
            Self::Real(g) => g.release_inner().await,
            #[cfg(any(test, feature = "test-util"))]
            Self::NoOp(_) => { /* no-op */ }
        }
        // Drop will now see `released = true` and do nothing
    }

    /// Start a background task that periodically renews the lease.
    /// The renewal task will be automatically cancelled when the guard is dropped.
    /// This method should be called on an `Arc<SnapshotLeaseGuard>` after acquisition.
    pub fn start_renewal(self: &Arc<Self>) {
        match self.as_ref() {
            Self::Real(g) => g.start_renewal(Arc::clone(self)),
            #[cfg(any(test, feature = "test-util"))]
            Self::NoOp(_) => { /* no-op */ }
        }
    }
}

/// Real lease guard that coordinates via metadata store.
/// Note: This type is intentionally `pub` only for the enum variant visibility,
/// but callers should not destructure the enum - use the SnapshotLeaseGuard methods instead.
pub struct RealLeaseGuard {
    partition_id: PartitionId,
    lease_id: Ulid,
    holder: GenerationalNodeId,
    /// Expiry time as u64 milliseconds for atomic access during renewal
    expires_at: AtomicU64,
    metadata_store_client: MetadataStoreClient,
    /// Version for CAS writes, protected by mutex for renewal updates
    version: Mutex<Version>,
    released: AtomicBool,
    /// Cancellation token for the renewal task, cancelled on drop
    renewal_cancel: CancellationToken,
}

impl RealLeaseGuard {
    fn new(
        partition_id: PartitionId,
        lease: SnapshotLeaseValue,
        metadata_store_client: MetadataStoreClient,
        version: Version,
    ) -> Self {
        Self {
            partition_id,
            lease_id: lease.lease_id,
            holder: lease.holder,
            expires_at: AtomicU64::new(lease.expires_at.as_u64()),
            metadata_store_client,
            version: Mutex::new(version),
            released: AtomicBool::new(false),
            renewal_cancel: CancellationToken::new(),
        }
    }

    fn expires_at(&self) -> u64 {
        self.expires_at.load(Ordering::Acquire)
    }

    fn is_valid(&self) -> bool {
        let now = WallClock.recent().as_u64();
        now + LEASE_SAFETY_MARGIN_MS < self.expires_at()
    }

    fn is_not_expired(&self) -> bool {
        WallClock.recent().as_u64() < self.expires_at()
    }

    fn remaining_time(&self) -> Duration {
        let now = WallClock.recent().as_u64();
        Duration::from_millis(self.expires_at().saturating_sub(now))
    }

    fn operation_deadline(&self) -> MillisSinceEpoch {
        MillisSinceEpoch::new(self.expires_at().saturating_sub(LEASE_SAFETY_MARGIN_MS))
    }

    async fn renew(&self) -> Result<(), LeaseError> {
        let key = lease_key(self.partition_id);
        let current_version = *self.version.lock();

        let stored: Option<SnapshotLeaseValue> =
            self.metadata_store_client.get(key.clone()).await?;
        let stored_lease = stored.ok_or(LeaseError::LeaseExpired)?;

        if stored_lease.lease_id != self.lease_id {
            return Err(LeaseError::LeaseExpired);
        }

        let new_expires = MillisSinceEpoch::new(WallClock.recent().as_u64() + LEASE_DURATION_MS);
        let renewed_lease = SnapshotLeaseValue {
            holder: self.holder,
            lease_id: self.lease_id,
            expires_at: new_expires,
            version: current_version.next(),
        };

        self.metadata_store_client
            .put(
                key,
                &renewed_lease,
                Precondition::MatchesVersion(current_version),
            )
            .await?;

        self.expires_at.store(new_expires.as_u64(), Ordering::Release);
        *self.version.lock() = current_version.next();

        debug!(partition_id = %self.partition_id, "Snapshot lease renewed");
        Ok(())
    }

    fn start_renewal(&self, guard: Arc<SnapshotLeaseGuard>) {
        let cancel = self.renewal_cancel.clone();
        let partition_id = self.partition_id;

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(LEASE_RENEWAL_INTERVAL_MS)) => {
                        match guard.as_ref() {
                            SnapshotLeaseGuard::Real(g) => {
                                if let Err(e) = g.renew().await {
                                    warn!(%partition_id, error = %e, "Lease renewal failed");
                                    break;
                                }
                            }
                            #[cfg(any(test, feature = "test-util"))]
                            SnapshotLeaseGuard::NoOp(_) => {}
                        }
                    }
                }
            }
        });
    }

    async fn release_inner(&mut self) {
        if self.released.swap(true, Ordering::AcqRel) {
            return;
        }

        let key = lease_key(self.partition_id);

        // Read current lease to verify we still hold it
        let current: Option<SnapshotLeaseValue> =
            match self.metadata_store_client.get(key.clone()).await {
                Ok(v) => v,
                Err(e) => {
                    debug!(
                        partition_id = %self.partition_id,
                        error = %e,
                        "Failed to read lease during release"
                    );
                    return;
                }
            };

        let Some(current) = current else {
            debug!(partition_id = %self.partition_id, "No lease to release");
            return;
        };

        // Verify we still hold this lease
        if current.lease_id != self.lease_id {
            debug!(
                partition_id = %self.partition_id,
                our_lease_id = %self.lease_id,
                current_lease_id = %current.lease_id,
                "Lease was taken over, not releasing"
            );
            return;
        }

        // Write an expired lease to allow immediate reacquisition
        let expired = SnapshotLeaseValue::expired(self.holder, self.lease_id)
            .with_version(current.version.next());

        match self
            .metadata_store_client
            .put(key, &expired, Precondition::MatchesVersion(current.version))
            .await
        {
            Ok(()) => {
                debug!(partition_id = %self.partition_id, "Released snapshot lease");
            }
            Err(WriteError::FailedPrecondition(_)) => {
                debug!(
                    partition_id = %self.partition_id,
                    "Lease changed during release, skipping"
                );
            }
            Err(e) => {
                debug!(
                    partition_id = %self.partition_id,
                    error = %e,
                    "Failed to release lease"
                );
            }
        }
    }

    fn spawn_release_task(&mut self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let client = self.metadata_store_client.clone();
                let partition_id = self.partition_id;
                let version = *self.version.lock();
                let lease_id = self.lease_id;
                let holder = self.holder;

                handle.spawn(async move {
                    let key = lease_key(partition_id);
                    let expired = SnapshotLeaseValue::expired(holder, lease_id)
                        .with_version(version.next());

                    match client
                        .put(key, &expired, Precondition::MatchesVersion(version))
                        .await
                    {
                        Ok(()) => {
                            debug!(%partition_id, "Lease released via Drop");
                        }
                        Err(WriteError::FailedPrecondition(_)) => {
                            debug!(
                                %partition_id,
                                "Lease release via Drop failed: version mismatch (lease was likely taken over)"
                            );
                        }
                        Err(e) => {
                            debug!(
                                %partition_id,
                                error = %e,
                                "Lease release via Drop failed"
                            );
                        }
                    }
                });

                debug!(
                    partition_id = %self.partition_id,
                    "Snapshot lease dropped, spawned async release"
                );
            } else {
                warn!(
                    partition_id = %self.partition_id,
                    "Snapshot lease dropped without release - no tokio runtime available"
                );
            }
        }
    }
}

impl Drop for RealLeaseGuard {
    fn drop(&mut self) {
        self.renewal_cancel.cancel();
        self.spawn_release_task();
    }
}

/// No-op lease guard for testing without cluster infrastructure
#[cfg(any(test, feature = "test-util"))]
pub struct NoOpLeaseGuard {
    partition_id: PartitionId,
    lease_id: Ulid,
    expires_at: MillisSinceEpoch,
}

#[cfg(any(test, feature = "test-util"))]
impl NoOpLeaseGuard {
    fn is_valid(&self) -> bool {
        let now = WallClock.recent().as_u64();
        now + LEASE_SAFETY_MARGIN_MS < self.expires_at.as_u64()
    }

    fn is_not_expired(&self) -> bool {
        WallClock.recent() < self.expires_at
    }

    fn remaining_time(&self) -> Duration {
        let now = WallClock.recent().as_u64();
        Duration::from_millis(self.expires_at.as_u64().saturating_sub(now))
    }

    fn operation_deadline(&self) -> MillisSinceEpoch {
        MillisSinceEpoch::new(
            self.expires_at
                .as_u64()
                .saturating_sub(LEASE_SAFETY_MARGIN_MS),
        )
    }
}

/// Manages snapshot lease acquisition and release via metadata store
#[derive(Clone)]
pub struct SnapshotLeaseManager {
    metadata_store_client: MetadataStoreClient,
}

impl SnapshotLeaseManager {
    /// Create a new lease manager
    pub fn new(metadata_store_client: MetadataStoreClient) -> Self {
        Self {
            metadata_store_client,
        }
    }

    /// Acquire a lease for the given partition.
    ///
    /// Returns error if another valid lease exists or if the metadata store is unavailable.
    /// Transient failures (network issues, metadata store unavailability) are propagated
    /// as errors; callers should implement retry logic at a higher level if needed.
    pub async fn acquire(
        &self,
        partition_id: PartitionId,
    ) -> Result<SnapshotLeaseGuard, LeaseError> {
        let my_node_id = Metadata::with_current(|m| m.my_node_id());
        let key = lease_key(partition_id);

        // Create new lease
        let new_lease = SnapshotLeaseValue::new(my_node_id);
        let new_lease_id = new_lease.lease_id;

        // Check existing lease
        let existing: Option<SnapshotLeaseValue> =
            self.metadata_store_client.get(key.clone()).await?;

        match existing {
            None => {
                // No existing lease, try to create
                let written_version = Version::MIN;
                let lease_to_write = new_lease.with_version(written_version);
                match self
                    .metadata_store_client
                    .put(key.clone(), &lease_to_write, Precondition::DoesNotExist)
                    .await
                {
                    Ok(()) => {
                        debug!(
                            partition_id = %partition_id,
                            lease_id = %new_lease_id,
                            "Acquired snapshot lease (new)"
                        );

                        Ok(SnapshotLeaseGuard::Real(RealLeaseGuard::new(
                            partition_id,
                            lease_to_write,
                            self.metadata_store_client.clone(),
                            written_version,
                        )))
                    }
                    Err(WriteError::FailedPrecondition(_)) => {
                        // Another node created a lease between our read and write, re-read
                        let current: Option<SnapshotLeaseValue> =
                            self.metadata_store_client.get(key).await?;
                        if let Some(current_lease) = current {
                            if current_lease.is_expired() {
                                // Race but lease is expired, caller can retry
                                Err(LeaseError::MetadataWrite(WriteError::FailedPrecondition(
                                    "Concurrent lease creation, please retry".into(),
                                )))
                            } else if current_lease.holder == my_node_id {
                                warn!(
                                    %partition_id,
                                    existing_lease_id = %current_lease.lease_id,
                                    new_lease_id = %new_lease_id,
                                    "Same node attempted concurrent lease acquisition - this may indicate a bug"
                                );
                                Err(LeaseError::ConcurrentSameNode {
                                    existing: current_lease.lease_id,
                                    new: new_lease_id,
                                })
                            } else {
                                Err(LeaseError::Held {
                                    holder: current_lease.holder,
                                    lease_id: current_lease.lease_id,
                                    remaining_millis: current_lease.remaining_millis(),
                                })
                            }
                        } else {
                            // Very unlikely: lease was created then deleted
                            Err(LeaseError::MetadataWrite(WriteError::FailedPrecondition(
                                "Concurrent lease modification, please retry".into(),
                            )))
                        }
                    }
                    Err(e) => Err(e.into()),
                }
            }
            Some(existing_lease) => {
                if existing_lease.is_expired() {
                    // Lease expired, take over
                    let written_version = existing_lease.version.next();
                    let lease_to_write = new_lease.with_version(written_version);
                    self.metadata_store_client
                        .put(
                            key,
                            &lease_to_write,
                            Precondition::MatchesVersion(existing_lease.version),
                        )
                        .await?;

                    debug!(
                        partition_id = %partition_id,
                        lease_id = %new_lease_id,
                        previous_holder = %existing_lease.holder,
                        "Acquired snapshot lease (expired takeover)"
                    );

                    // Store the WRITTEN version, not the precondition version
                    Ok(SnapshotLeaseGuard::Real(RealLeaseGuard::new(
                        partition_id,
                        lease_to_write,
                        self.metadata_store_client.clone(),
                        written_version,
                    )))
                } else if existing_lease.holder == my_node_id {
                    // Same node but different operation - concurrent ops from same node
                    warn!(
                        %partition_id,
                        existing_lease_id = %existing_lease.lease_id,
                        new_lease_id = %new_lease_id,
                        "Same node attempted concurrent lease acquisition - this may indicate a bug"
                    );
                    Err(LeaseError::ConcurrentSameNode {
                        existing: existing_lease.lease_id,
                        new: new_lease_id,
                    })
                } else {
                    // Another node holds a valid lease
                    Err(LeaseError::Held {
                        holder: existing_lease.holder,
                        lease_id: existing_lease.lease_id,
                        remaining_millis: existing_lease.remaining_millis(),
                    })
                }
            }
        }
    }
}

/// No-op lease manager for testing without cluster infrastructure.
/// Always succeeds and returns guards that are always valid (far-future expiry).
#[cfg(any(test, feature = "test-util"))]
#[derive(Clone, Default)]
pub struct NoOpLeaseManager;

#[cfg(any(test, feature = "test-util"))]
impl NoOpLeaseManager {
    pub fn new() -> Self {
        Self
    }

    pub async fn acquire(
        &self,
        partition_id: PartitionId,
    ) -> Result<SnapshotLeaseGuard, LeaseError> {
        // Far-future expiry: now + 1 year (in ms)
        let expires_at = MillisSinceEpoch::new(
            WallClock.recent().as_u64() + 365 * 24 * 60 * 60 * 1000,
        );
        Ok(SnapshotLeaseGuard::NoOp(NoOpLeaseGuard {
            partition_id,
            lease_id: Ulid::new(),
            expires_at,
        }))
    }
}
