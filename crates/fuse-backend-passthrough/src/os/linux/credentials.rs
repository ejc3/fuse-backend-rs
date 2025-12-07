// Copyright (C) 2025 Alibaba Cloud. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE-BSD-3-Clause file.

//! Linux credentials helpers for the passthrough file system: thread-scoped
//! filesystem uid/gid switching, supplementary groups and the killpriv capability drop.

use std::io;

use fuse_backend_core::api::filesystem::Context;
use log::{debug, error};

/// RAII guard for temporarily switching filesystem uid/gid credentials.
///
/// Uses setfsuid()/setfsgid() syscalls which ONLY affect filesystem access
/// checks for the calling thread. Unlike setresuid/setresgid, these do NOT
/// change the real/effective uid, so the process retains access to /proc/self/fd/.
///
/// This is critical because the passthrough file system internally uses
/// readlinkat on /proc/self/fd/ to resolve inode paths - if we changed euid to
/// non-root, those operations would fail with EACCES.
///
/// # Thread Safety
///
/// setfsuid() and setfsgid() are inherently per-thread on Linux - they do not
/// use glibc's signal-based synchronization that setresuid/setresgid use to
/// comply with POSIX. This makes them ideal for multi-threaded file servers
/// that need to serve multiple users concurrently in different threads.
///
/// See: https://man7.org/linux/man-pages/man2/setfsuid.2.html
#[derive(Debug)]
pub(crate) struct ScopedCreds {
    original_fsuid: libc::uid_t,
    original_fsgid: libc::gid_t,
}

impl ScopedCreds {
    /// Switch filesystem credentials to the given uid/gid.
    /// Returns None if both uid and gid are 0 (already root).
    fn new(uid: libc::uid_t, gid: libc::gid_t) -> io::Result<Option<ScopedCreds>> {
        debug!("set_creds: switching to uid={} gid={}", uid, gid);
        if uid == 0 && gid == 0 {
            // Nothing to do since we are already uid/gid 0.
            debug!("set_creds: uid=0 gid=0, nothing to do");
            return Ok(None);
        }

        // setfsuid/setfsgid return the PREVIOUS value, not an error code.
        // To detect errors, we call twice: first to set, then to verify.

        // Change gid first, because changing the uid first might drop the
        // privilege needed to change the gid.
        let original_fsgid = unsafe { libc::setfsgid(gid) } as libc::gid_t;
        // Verify the change took effect
        let verify_gid = unsafe { libc::setfsgid(gid) } as libc::gid_t;
        debug!(
            "set_creds: setfsgid({}) returned original={} verify={}",
            gid, original_fsgid, verify_gid
        );
        if verify_gid != gid {
            // Restore and return error
            unsafe { libc::setfsgid(original_fsgid) };
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("setfsgid({}) failed, got {}", gid, verify_gid),
            ));
        }

        // Now change uid
        let original_fsuid = unsafe { libc::setfsuid(uid) } as libc::uid_t;
        // Verify the change took effect
        let verify_uid = unsafe { libc::setfsuid(uid) } as libc::uid_t;
        debug!(
            "set_creds: setfsuid({}) returned original={} verify={}",
            uid, original_fsuid, verify_uid
        );
        if verify_uid != uid {
            // Restore both and return error
            unsafe { libc::setfsgid(original_fsgid) };
            unsafe { libc::setfsuid(original_fsuid) };
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("setfsuid({}) failed, got {}", uid, verify_uid),
            ));
        }

        debug!(
            "set_creds: success, original_fsuid={} original_fsgid={}",
            original_fsuid, original_fsgid
        );
        Ok(Some(ScopedCreds {
            original_fsuid,
            original_fsgid,
        }))
    }
}

impl Drop for ScopedCreds {
    fn drop(&mut self) {
        // Restore original credentials (order doesn't matter for restore)
        unsafe { libc::setfsuid(self.original_fsuid) };
        unsafe { libc::setfsgid(self.original_fsgid) };
    }
}

/// Switch the calling thread's filesystem credentials to `(uid, gid)` until the
/// returned guard is dropped.
pub(crate) fn set_creds(uid: libc::uid_t, gid: libc::gid_t) -> io::Result<Option<ScopedCreds>> {
    ScopedCreds::new(uid, gid)
}

/// Switch to the caller in `ctx` for a request whose permission check the file system
/// repeats on the backing file, when the transport forwarded the caller's supplementary
/// groups (`ctx.supplementary_groups` is `Some`, an empty list included).
///
/// A plain FUSE request carries only the uid and the primary gid, so a check made with
/// those alone refuses what the caller's supplementary groups allow, for example a lookup
/// in a directory only a group member may search, which the kernel already permitted with
/// `default_permissions`. Without the groups the request runs with the server's own
/// credentials, as it did before this check was added.
pub(crate) fn set_checking_creds(ctx: &Context) -> io::Result<Option<ScopedCreds>> {
    if ctx.supplementary_groups.is_none() {
        return Ok(None);
    }
    set_creds(ctx.uid, ctx.gid)
}

/// RAII guard that temporarily adds a supplementary group to the current
/// thread's group list.
///
/// The FUSE_CREATE_SUPP_GROUP extension tells the server which supplementary
/// group of the caller matches the parent directory's group, so that objects
/// created in setgid directories get the correct group ownership.
#[derive(Debug)]
pub(crate) struct ScopedSuppGroups {
    old_groups: Vec<libc::gid_t>,
}

impl ScopedSuppGroups {
    /// Add `supp_gid` to the supplementary group list of the current thread.
    /// Does nothing and returns `None` if `supp_gid` is `None`.  The original
    /// group list is restored when the returned guard is dropped.
    pub(crate) fn new(supp_gid: Option<libc::gid_t>) -> io::Result<Option<Self>> {
        let gid = match supp_gid {
            Some(gid) => gid,
            None => return Ok(None),
        };

        // Save the current supplementary group list.
        let count = unsafe { libc::getgroups(0, std::ptr::null_mut()) };
        if count < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut old_groups = vec![0 as libc::gid_t; count as usize];
        if count > 0 {
            let res = unsafe { libc::getgroups(count, old_groups.as_mut_ptr()) };
            if res < 0 {
                return Err(io::Error::last_os_error());
            }
            old_groups.truncate(res as usize);
        }

        // Invoke the syscall directly so that only the calling thread's
        // credentials are changed: glibc's setgroups() changes every thread's.
        // setgroups() needs CAP_SETGID, which set_creds() leaves in place.
        let res = unsafe { libc::syscall(libc::SYS_setgroups, 1, [gid].as_ptr()) };
        if res < 0 {
            return Err(io::Error::last_os_error());
        }

        Ok(Some(ScopedSuppGroups { old_groups }))
    }
}

impl Drop for ScopedSuppGroups {
    fn drop(&mut self) {
        let res = unsafe {
            libc::syscall(
                libc::SYS_setgroups,
                self.old_groups.len(),
                self.old_groups.as_ptr(),
            )
        };
        if res < 0 {
            error!(
                "fuse: failed to restore supplementary groups: {}",
                io::Error::last_os_error(),
            );
        }
    }
}

pub(crate) struct CapFsetid {}

impl Drop for CapFsetid {
    fn drop(&mut self) {
        if let Err(e) = caps::raise(None, caps::CapSet::Effective, caps::Capability::CAP_FSETID) {
            error!("fail to restore thread cap_fsetid: {}", e);
        };
    }
}

pub(crate) fn drop_cap_fsetid() -> io::Result<Option<CapFsetid>> {
    // Use unwrap_or(false) instead of propagating error - if we can't check
    // capabilities, assume we don't have them and continue without error
    let has_cap =
        caps::has_cap(None, caps::CapSet::Effective, caps::Capability::CAP_FSETID).unwrap_or(false);
    if !has_cap {
        return Ok(None);
    }
    caps::drop(None, caps::CapSet::Effective, caps::Capability::CAP_FSETID).map_err(|_e| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            "failed to drop CAP_FSETID capability",
        )
    })?;
    Ok(Some(CapFsetid {}))
}
