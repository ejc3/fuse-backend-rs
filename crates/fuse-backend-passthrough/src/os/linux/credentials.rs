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
///
/// # Supplementary Groups
///
/// FUSE protocol only passes uid and primary gid in requests, not supplementary groups.
/// The caller must forward supplementary groups via the Context struct. We adopt them
/// using setgroups() raw syscall for per-thread credential switching.
#[derive(Debug)]
pub(crate) struct ScopedCreds {
    original_fsuid: libc::uid_t,
    original_fsgid: libc::gid_t,
    /// The thread's supplementary groups before the switch, when it replaced them.
    original_groups: Option<Vec<libc::gid_t>>,
}

/// Thread-local setgroups using raw syscall.
///
/// IMPORTANT: We use the raw SYS_setgroups syscall instead of libc::setgroups()
/// because glibc's NPTL wrapper signals ALL threads to change credentials for
/// POSIX compliance. The raw kernel syscall is per-thread, which is what we need
/// for a multi-threaded FUSE server where each thread handles different users.
///
/// See: https://man7.org/linux/man-pages/man7/nptl.7.html
/// See: https://github.com/rfjakob/gocryptfs (uses same approach)
unsafe fn setgroups_thread(groups: &[libc::gid_t]) -> libc::c_long {
    libc::syscall(
        libc::SYS_setgroups,
        groups.len() as libc::size_t,
        groups.as_ptr(),
    )
}

/// Thread-local getgroups using raw syscall.
///
/// Like setgroups_thread, this uses the raw syscall to get per-thread groups.
unsafe fn getgroups_thread(size: libc::c_int, list: *mut libc::gid_t) -> libc::c_long {
    libc::syscall(libc::SYS_getgroups, size, list)
}

/// Get current supplementary groups for this thread
fn get_current_groups() -> io::Result<Vec<libc::gid_t>> {
    // First call with size 0 to get the actual count
    let count = unsafe { getgroups_thread(0, std::ptr::null_mut()) };
    if count < 0 {
        return Err(io::Error::last_os_error());
    }

    if count == 0 {
        return Ok(Vec::new());
    }

    let mut groups = vec![0 as libc::gid_t; count as usize];
    let actual = unsafe { getgroups_thread(count as libc::c_int, groups.as_mut_ptr()) };
    if actual < 0 {
        return Err(io::Error::last_os_error());
    }

    groups.truncate(actual as usize);
    Ok(groups)
}

impl ScopedCreds {
    /// Switch filesystem credentials to the given uid/gid/groups.
    /// Returns None if both uid and gid are 0 (already root).
    ///
    /// The `supplementary_groups` parameter allows passing supplementary groups
    /// to adopt for the duration of the filesystem operation.
    fn new(
        uid: libc::uid_t,
        gid: libc::gid_t,
        supplementary_groups: Option<&[libc::gid_t]>,
    ) -> io::Result<Option<ScopedCreds>> {
        debug!("set_creds: switching to uid={} gid={}", uid, gid);
        if uid == 0 && gid == 0 {
            // Nothing to do since we are already uid/gid 0.
            debug!("set_creds: uid=0 gid=0, nothing to do");
            return Ok(None);
        }

        // Capability gate (rootless support): the per-request fs-credential switch below
        // uses setfsuid/setfsgid, which only take effect with CAP_SETUID/CAP_SETGID. A
        // server running as an unprivileged user has no caps, so setfsuid is a silent no-op
        // and the verify-and-hard-fail below would return PermissionDenied for every
        // request from another user. Skip the switch when we lack the caps: the op then
        // runs as the server's own uid, and a mount that needs DAC enforcement uses
        // default_permissions, so the client kernel checks the forwarded uid/gid before
        // the request reaches us. A privileged server keeps the caps, so the switch and
        // full POSIX enforcement are unchanged there.
        let can_setid = caps::has_cap(None, caps::CapSet::Effective, caps::Capability::CAP_SETUID)
            .unwrap_or(false)
            && caps::has_cap(None, caps::CapSet::Effective, caps::Capability::CAP_SETGID)
                .unwrap_or(false);
        if !can_setid {
            debug!(
                "set_creds: lacking CAP_SETUID/CAP_SETGID, skipping fs-cred switch; \
                 op runs as server uid"
            );
            return Ok(None);
        }

        // Adopt the forwarded supplementary groups, an empty list included: the caller is in
        // no other group, and keeping the server's own groups would grant their access.
        // Without a list the thread's groups are left alone (ScopedSuppGroups adopts
        // supp_gid for create-family requests).
        debug!("set_creds: supplementary_groups={:?}", supplementary_groups);

        // Set supplementary groups first (before dropping privileges)
        // Use raw syscall for per-thread behavior (not glibc's process-wide wrapper)
        let mut original_groups = None;
        if let Some(caller_groups) = supplementary_groups {
            // Get current groups before we change anything
            let groups = get_current_groups().unwrap_or_default();
            debug!("set_creds: original_groups={:?}", groups);
            let ret = unsafe { setgroups_thread(caller_groups) };
            if ret < 0 {
                let err = io::Error::last_os_error();
                debug!("set_creds: setgroups({:?}) failed: {}", caller_groups, err);
                // Don't fail - continue without supplementary groups
                // This can happen if we don't have CAP_SETGID
            } else {
                debug!("set_creds: setgroups({:?}) succeeded", caller_groups);
                original_groups = Some(groups);
            }
        }
        let restore_groups = |original_groups: &Option<Vec<libc::gid_t>>| {
            if let Some(groups) = original_groups {
                unsafe { setgroups_thread(groups) };
            }
        };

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
            // Restore groups and return error
            restore_groups(&original_groups);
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
            // Restore all and return error
            restore_groups(&original_groups);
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
            original_groups,
        }))
    }
}

impl Drop for ScopedCreds {
    fn drop(&mut self) {
        // Restore original credentials (order: uid first, then gid, then groups)
        // Restore uid first so we have privileges to restore groups
        unsafe { libc::setfsuid(self.original_fsuid) };
        unsafe { libc::setfsgid(self.original_fsgid) };
        // Restore supplementary groups using raw syscall for per-thread behavior
        if let Some(groups) = &self.original_groups {
            unsafe { setgroups_thread(groups) };
        }
    }
}

/// Switch the calling thread's filesystem credentials to the caller in `ctx` until the
/// returned guard is dropped. Uses `ctx.supplementary_groups` when the transport
/// forwarded them, together with `ctx.supp_gid` (which `ScopedSuppGroups` adopts on its
/// own when no list is forwarded).
pub(crate) fn set_creds_from_context(ctx: &Context) -> io::Result<Option<ScopedCreds>> {
    let groups = ctx.supplementary_groups.as_ref().map(|groups| {
        let mut groups = groups.clone();
        if let Some(gid) = ctx.supp_gid {
            if !groups.contains(&gid) {
                groups.push(gid);
            }
        }
        groups
    });
    ScopedCreds::new(ctx.uid, ctx.gid, groups.as_deref())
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
    set_creds_from_context(ctx)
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
