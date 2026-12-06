use std::{fs, io::Read, path::Path};

pub(super) struct SourceFile {
    pub(super) bytes: Vec<u8>,
    #[cfg(unix)]
    access_mode: u32,
}

impl SourceFile {
    pub(super) fn read(path: &Path, limit: u64) -> Result<Self, String> {
        let file = fs::File::open(path).map_err(|e| e.to_string())?;
        let metadata = file.metadata().map_err(|e| e.to_string())?;
        if metadata.len() > limit {
            return Err("gliner package byte limit exceeded".into());
        }
        let mut bytes = Vec::new();
        file.take(limit.saturating_add(1)).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        if bytes.len() as u64 > limit {
            return Err("gliner package byte limit exceeded".into());
        }
        Ok(Self {
            bytes,
            #[cfg(unix)]
            access_mode: std::os::unix::fs::PermissionsExt::mode(&metadata.permissions()) & 0o777,
        })
    }

    #[cfg(unix)]
    pub(super) fn require_owner_read(&self, name: &str) -> Result<(), String> {
        if !owner_can_read(self.access_mode) {
            return Err(format!("cannot export {name}: source mode must grant owner read permission"));
        }
        Ok(())
    }

    #[cfg(unix)]
    pub(super) fn write_copy(&self, path: &Path) -> std::io::Result<()> {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        // Publish the source access bits only after the checked bytes are written.
        let mut file = fs::OpenOptions::new().write(true).create_new(true).mode(0o000).open(path)?;
        file.write_all(&self.bytes)?;
        file.set_permissions(fs::Permissions::from_mode(self.access_mode))
    }

    #[cfg(not(unix))]
    pub(super) fn write_copy(&self, path: &Path) -> std::io::Result<()> {
        fs::write(path, &self.bytes)
    }
}

/// The exporting user owns each copy and gets the source's access bits, so
/// a mode without owner read would leave a copy its owner cannot read.
#[cfg(unix)]
pub(super) fn owner_can_read(mode: u32) -> bool {
    mode & 0o400 != 0
}
