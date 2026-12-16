//! Host adapter policy. Only the selected adapter publishes translator settings.
//! Candidate selection, the guest DXGI shim and offline translation are distinct.
use std::env::VarError;
use std::sync::{LazyLock, OnceLock};

use larp_shader::emit;

pub(crate) const AMD: u32 = 0x1002;
pub(crate) const NVIDIA: u32 = 0x10de;
const INTEL: u32 = 0x8086;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Other(u32),
}

impl From<u32> for Vendor {
    fn from(id: u32) -> Self {
        match id {
            NVIDIA => Self::Nvidia,
            AMD => Self::Amd,
            INTEL => Self::Intel,
            other => Self::Other(other),
        }
    }
}

impl Vendor {
    fn id(self) -> u32 {
        match self {
            Self::Nvidia => NVIDIA,
            Self::Amd => AMD,
            Self::Intel => INTEL,
            Self::Other(id) => id,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuFamily {
    Rdna2,
    Rdna3,
    Rdna4,
    NvidiaBlackwell,
    Other,
}

impl GpuFamily {
    fn detect(vendor: Vendor, device: u32, name: &str) -> Self {
        match vendor {
            Vendor::Amd => match device {
                // Only the reported Navi 31-33 IDs are known safe for glass.
                // The RX 7600M XT (73F0) sits inside an older Navi range.
                0x744C | 0x747E | 0x73F0 | 0x7480 | 0x7483 | 0x7499 | 0x749F => Self::Rdna3,
                0x7550 | 0x7590 => Self::Rdna4,
                id if emit::rdna2_device(id) => Self::Rdna2,
                _ => Self::Other,
            },
            Vendor::Nvidia if blackwell(name) => Self::NvidiaBlackwell,
            _ => Self::Other,
        }
    }
}

pub(crate) struct HostPolicy {
    pub vendor: Vendor,
    pub device_id: u32,
    pub family: GpuFamily,
    // Queried only for the native Blackwell shadow workaround.
    pub driver_version: Option<u64>,
    pub shadow_od: bool,
    pub journal_startup_psos: bool,
    pub static_sampler_order_nvidia: bool,
    pub adaptive_driver_cache: bool,
    pub skip_amd_glass_prepass: bool,
    glass_setting: &'static str,
    pub compiler_guard: bool,
    pub pipeline_worker_cap: Option<usize>,
    pub probe_large_heap: bool,
    pub radeon_descriptor_holds: bool,
    pub cbv_stride_word: bool,
    pub tiles_after_copies: bool,
    pub tiled_alias_allowed: bool,
    pub whole_buffers: bool,
    pub limit_pager_budget: bool,
    pub drop_unbuilt_rt: bool,
    pub keep_blas_compaction: bool,
    pub compact_prebuilt_rt: bool,
    pub keep_updatable_rt_whole: bool,
    pub order_rt_position_copies: bool,
    // Snapshot for reporting. The translator owns this switch and its override.
    pub bvh_fences: bool,
}

impl HostPolicy {
    fn detect(
        vendor: Vendor,
        device_id: u32,
        name: &str,
        wine: bool,
        umd: impl FnOnce() -> Option<u64>,
        read: impl Fn(&str) -> Result<String, VarError>,
    ) -> Self {
        let family = GpuFamily::detect(vendor, device_id, name);
        let amd = vendor == Vendor::Amd;
        let native_nvidia = vendor == Vendor::Nvidia && !wine;
        let nvidia_wine = vendor == Vendor::Nvidia && wine;
        let driver_version = if !wine && family == GpuFamily::NvidiaBlackwell {
            umd()
        } else {
            None
        };
        // VGLALALA #1161, vodka-rdna #27 and v1.3.0 (#41, #47). The breakable-glass
        // prepass can hang or crash amdxc64 on RDNA 2 and 4. Resolve the override
        // once for both offline preparation and live creation, even with cached blobs.
        let (glass, glass_setting) = if amd {
            glass_override(read("LARP_AMD_GLASS_PREPASS"))
        } else {
            (None, "n/a")
        };
        let setting = |key: &str| read(key).ok();
        Self {
            vendor,
            device_id,
            family,
            driver_version,
            shadow_od: affected_shadow_driver(driver_version),
            journal_startup_psos: amd && wine,
            static_sampler_order_nvidia: native_nvidia,
            adaptive_driver_cache: native_nvidia,
            skip_amd_glass_prepass: amd && !glass.unwrap_or(family == GpuFamily::Rdna3),
            glass_setting,
            compiler_guard: cfg!(all(windows, target_env = "msvc", target_arch = "x86_64"))
                && compiler_guard(amd, wine, setting("LARP_COMPILER_GUARD").as_deref()),
            pipeline_worker_cap: amd.then_some(8),
            probe_large_heap: probe_large_heap(wine, amd, setting("LARP_UNCAPPED_VIEWS").as_deref()),
            radeon_descriptor_holds: amd,
            cbv_stride_word: amd,
            tiles_after_copies: new_tiles_after_copies(amd, setting("LARP_TILES_AFTER_COPIES").as_deref()),
            // Measured only on native NVIDIA. Preserve the existing Intel/other path.
            tiled_alias_allowed: !amd && !wine,
            whole_buffers: setting("LARP_WINE_NO_SPARSE").map_or(nvidia_wine, |v| v.trim() != "0"),
            limit_pager_budget: nvidia_wine,
            drop_unbuilt_rt: drop_unbuilt_for(amd, setting("LARP_DROP_UNBUILT_RT").as_deref()),
            keep_blas_compaction: amd,
            // Restrict the default to native NVIDIA. Clancy reported device
            // loss on the RX 9000 series during prebuilt copies.
            compact_prebuilt_rt: match setting("LARP_RT_COMPACT_PREBUILT").as_deref().map(str::trim) {
                Some("0") => false,
                Some("1") => true,
                _ => native_nvidia,
            },
            keep_updatable_rt_whole: nvidia_wine,
            order_rt_position_copies: nvidia_wine,
            bvh_fences: amd,
        }
    }

    pub(crate) fn defaults(
        vendor: Vendor,
        device: u32,
        name: &str,
        wine: bool,
        umd: impl FnOnce() -> Option<u64>,
    ) -> Self {
        Self::detect(vendor, device, name, wine, umd, |_| Err(VarError::NotPresent))
    }

    pub(crate) fn skip_glass(&self, hash: &str) -> bool {
        self.skip_amd_glass_prepass && hash.eq_ignore_ascii_case("cad3ecfdcdcf2a7d")
    }

    /// Adapted from @lysergia25's larpcity/larp #6204 and @dekrom's #4021.
    /// On NVIDIA under vkd3d-proton, refitting a compacted structure can fault
    /// the GPU (Xid 13/109). The size answer and the copy must agree.
    pub(crate) fn keep_whole(&self, updatable: bool) -> bool {
        self.keep_updatable_rt_whole && updatable
    }

    pub(crate) fn order_position_copies(&self, copied: bool) -> bool {
        self.order_rt_position_copies && copied
    }

    fn log(&self) {
        let quirks = [
            (self.shadow_od, "shadow-od"),
            (self.journal_startup_psos, "journal-startup-psos"),
            (self.static_sampler_order_nvidia, "sampler-order"),
            (self.adaptive_driver_cache, "adaptive-cache"),
            (self.skip_amd_glass_prepass, "skip-glass"),
            (self.compiler_guard, "compiler-guard"),
            (!self.probe_large_heap, "portable-heap"),
            (self.radeon_descriptor_holds, "descriptor-holds"),
            (self.cbv_stride_word, "cbv-stride"),
            (self.tiles_after_copies, "tiles-after-copies"),
            (self.tiled_alias_allowed, "tiled-alias-allowed"),
            (self.whole_buffers, "whole-buffers"),
            (self.limit_pager_budget, "pager-cap"),
            (self.drop_unbuilt_rt, "drop-unbuilt-rt"),
            (self.keep_blas_compaction, "blas-compaction"),
            (self.compact_prebuilt_rt, "compact-prebuilt-rt"),
            (self.keep_updatable_rt_whole, "whole-updatable-rt"),
            (self.order_rt_position_copies, "order-position-copies"),
            (self.bvh_fences, "bvh-fences"),
            (emit::heap_first_lane_enabled(), "heap-first-lane"),
            (emit::coherent_views_enabled(), "coherent-views"),
            (emit::no_live_quads(), "no-live-quads"),
            (emit::classifier_uint(), "classifier-uint"),
        ];
        let driver = self.driver_version.map(|v| {
            format!(
                "{}.{}.{}.{}",
                v >> 48,
                (v >> 32) & 0xffff,
                (v >> 16) & 0xffff,
                v & 0xffff
            )
        });
        let active: Vec<_> = quirks.into_iter().filter_map(|(on, name)| on.then_some(name)).collect();
        tracing::info!(
            vendor = ?self.vendor, family = ?self.family,
            vendor_id = format_args!("{:#06x}", self.vendor.id()),
            device = format_args!("{:#06x}", self.device_id),
            driver = driver.as_deref(), quirks = %active.join(","),
            worker_cap = self.pipeline_worker_cap, LARP_AMD_GLASS_PREPASS = self.glass_setting,
            kills_go_on = emit::kills_go_on_key().as_deref().unwrap_or("off"),
            shader_opt = emit::shader_opt(), float_bits = emit::host_float_bits(),
            "host device: vendor policy"
        );
    }
}

/// Formats a DXGI UMD driver version and, for NVIDIA adapters, its five-digit
/// consumer release suffix matching the launcher's diagnostics formatter.
pub(crate) fn driver_labels(vendor: u32, version: Option<u64>) -> (String, Option<String>) {
    let Some(v) = version.filter(|&v| v != 0) else { return ("unknown".into(), None) };
    let [a, b, c, d] = [48, 32, 16, 0].map(|shift| (v >> shift) & 0xffffu64);
    let release = (Vendor::from(vendor) == Vendor::Nvidia && a != 0 && c % 10 != 0 && d <= 9999).then(|| {
        let digits = c % 10 * 10000 + d;
        format!("{}.{:02}", digits / 100, digits % 100)
    });
    (format!("{a}.{b}.{c}.{d}"), release)
}

static HOST: OnceLock<HostPolicy> = OnceLock::new();

/// Pre-device probes and offline WARP must not initialize or lock in a real host.
pub(crate) fn policy() -> &'static HostPolicy {
    /// Offline/pre-init fallback only. Assume native execution (wine = false)
    /// and ignore environment overrides until the host is initialized.
    static UNSELECTED: LazyLock<HostPolicy> =
        LazyLock::new(|| HostPolicy::defaults(Vendor::Other(0), 0, "", false, || None));
    HOST.get().unwrap_or_else(|| &UNSELECTED)
}

/// Before any worker, heap probe or cache key (vodka-rdna 830c64b, 48f5910).
pub(crate) fn init(
    vendor_id: u32,
    device_id: u32,
    name: &str,
    wave: Option<u32>,
    umd: impl FnOnce() -> Option<u64>,
) -> &'static HostPolicy {
    HOST.get_or_init(|| {
        let vendor = Vendor::from(vendor_id);
        let mut policy = HostPolicy::detect(vendor, device_id, name, crate::host::on_wine(), umd, |key| {
            std::env::var(key)
        });
        emit::set_host_nvidia(vendor == Vendor::Nvidia);
        emit::set_host_amd(vendor == Vendor::Amd);
        emit::set_host_rdna2(policy.family == GpuFamily::Rdna2);
        let rx_9000 = emit::set_host_rx_9000(vendor_id, device_id);
        debug_assert_eq!(rx_9000, policy.family == GpuFamily::Rdna4);
        if let Some(max) = wave {
            emit::set_host_max_wave(max);
        }
        policy.bvh_fences = emit::bvh_fences_enabled();
        policy.log();
        policy
    })
}

// Adapted from VGLALALA/vodka-rdna b6572d08, via iceboerg00/larp-amd
// be97eb5 (GPL-3.0). Keep the extra ordering opt-in on other adapters.
fn new_tiles_after_copies(amd: bool, setting: Option<&str>) -> bool {
    match setting.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => amd,
    }
}

// vkd3d can accept a larger heap even though replacement shaders still
// require the portable layout (PR #204).
fn probe_large_heap(wine: bool, amd: bool, uncapped: Option<&str>) -> bool {
    !wine && (!amd || uncapped.is_some_and(|v| v.trim() == "1"))
}

fn compiler_guard(amd: bool, wine: bool, value: Option<&str>) -> bool {
    amd && !wine && !value.is_some_and(|v| ["0", "off", "false"].iter().any(|s| v.trim().eq_ignore_ascii_case(s)))
}

fn drop_unbuilt_for(amd: bool, asked: Option<&str>) -> bool {
    match asked.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true") => true,
        Some("0" | "off" | "false") => false,
        _ => amd,
    }
}

fn glass_override(value: Result<String, std::env::VarError>) -> (Option<bool>, &'static str) {
    match value.as_deref().map(str::trim) {
        Ok("1") => (Some(true), "1"),
        Ok("0") => (Some(false), "0"),
        Err(std::env::VarError::NotPresent) => (None, "absent"),
        _ => (None, "invalid"),
    }
}

fn blackwell(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    let mut words = name.split_ascii_whitespace();
    words.clone().any(|word| word == "BLACKWELL")
        || (!words.clone().any(|word| matches!(word, "ADA" | "QUADRO"))
            && words.any(|word| word == "RTX")
            && words.next().is_some_and(|model| {
                let digits = model
                    .strip_suffix("TI")
                    .or_else(|| model.strip_suffix('D'))
                    .unwrap_or(model);
                matches!(digits.as_bytes(), [b'5', b'0', b'1'..=b'9', b'0'..=b'9'])
            }))
}

fn affected_shadow_driver(umd: Option<u64>) -> bool {
    // DXGI 32.0.16.1692 corresponds to NVIDIA 616.92.
    umd.is_some_and(|version| {
        let build = ((version >> 16) & 0xffff) as u32;
        let revision = (version & 0xffff) as u32;
        revision < 10_000 && (61600..62100).contains(&((build % 10) * 10_000 + revision))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_mappings_default_to_copy_ordering_only_on_amd() {
        for setting in [None, Some(""), Some("unknown")] {
            assert!(new_tiles_after_copies(true, setting));
            assert!(!new_tiles_after_copies(false, setting));
        }
    }

    #[test]
    fn new_mappings_allow_explicit_copy_ordering_overrides() {
        for amd in [false, true] {
            assert!(!new_tiles_after_copies(amd, Some(" 0 ")));
            assert!(new_tiles_after_copies(amd, Some(" 1 ")));
        }
    }

    #[test]
    fn unbuilt_rt_guard_defaults_to_radeon_only() {
        assert!(drop_unbuilt_for(true, None));
        assert!(!drop_unbuilt_for(false, None));
        assert!(!drop_unbuilt_for(true, Some(" OFF ")));
        assert!(drop_unbuilt_for(false, Some("1")));
        assert!(!drop_unbuilt_for(false, Some("invalid")));
    }

    #[test]
    fn portable_layout_on_wine_and_radeon() {
        assert!(probe_large_heap(false, false, None));
        assert!(!probe_large_heap(false, true, None));
        assert!(probe_large_heap(false, true, Some("1")));
        assert!(!probe_large_heap(true, false, None));
        assert!(!probe_large_heap(true, true, Some("1")));
    }

    #[test]
    fn compiler_guard_only_on_native_amd_unless_disabled() {
        for value in [None, Some("1"), Some(" ON "), Some("true"), Some("unknown")] {
            assert!(compiler_guard(true, false, value));
            assert!(!compiler_guard(false, false, value));
            assert!(!compiler_guard(true, true, value));
        }
        for value in ["0", " Off ", "FALSE"] {
            assert!(!compiler_guard(true, false, Some(value)));
        }
    }

    #[test]
    fn shadow_guard_requires_native_blackwell_and_an_affected_driver() {
        fn needs_shadow_od(vendor: u32, wine: bool, name: &str, umd: impl FnOnce() -> Option<u64>) -> bool {
            HostPolicy::defaults(Vendor::from(vendor), 0, name, wine, umd).shadow_od
        }
        let name = "NVIDIA GeForce RTX 5070 Ti";
        let umd = |revision: u64| (32u64 << 48) | (16u64 << 16) | revision;
        for (revision, expected) in [(1599, false), (1600, true), (1692, true), (2099, true), (2100, false)] {
            assert_eq!(needs_shadow_od(0x10de, false, name, || Some(umd(revision))), expected);
        }
        assert!(!needs_shadow_od(0x10de, false, name, || None));
        assert!(!needs_shadow_od(0x10de, false, name, || Some((15 << 16) | 9144)));
        assert!(!needs_shadow_od(0x10de, true, name, || panic!("Wine")));
        assert!(!needs_shadow_od(0x1002, false, name, || panic!("AMD")));
        for other in [
            "RTX 4090",
            "Quadro RTX 5000",
            "RTX 5000 Ada Generation",
            "RTX 500",
            "RTX 50000",
        ] {
            assert!(!needs_shadow_od(0x10de, false, other, || panic!("{other}")));
        }
        for model in [
            "RTX 5060 Ti",
            "RTX 5070TI",
            "RTX 5090 Laptop GPU",
            "RTX PRO 6000 Blackwell",
        ] {
            assert!(needs_shadow_od(0x10de, false, model, || Some(umd(1692))));
        }
    }

    #[test]
    fn glass_prepass_defaults_to_known_rdna3_devices() {
        for id in [0x744C, 0x747E, 0x73F0, 0x7480, 0x7483, 0x7499, 0x749F] {
            assert!(!defaults(AMD, id, false).skip_amd_glass_prepass, "{id:#06x}");
        }
        // Navi 21-24 were previously enabled. The compiler can hang during preparation.
        for id in [0x73A5, 0x73AF, 0x73BF, 0x73DF, 0x73EF, 0x73FF, 0x7424, 0x743F] {
            assert!(defaults(AMD, id, false).skip_glass("cad3ecfdcdcf2a7d"), "{id:#06x}");
        }
        // Unset, APU, RDNA 1, USB, Instinct, unknown, RX 9070 and RX 9060.
        for id in [0, 0x164E, 0x731F, 0x73A4, 0x7408, 0x74A1, 0x74FF, 0x7550, 0x7590] {
            assert!(defaults(AMD, id, false).skip_amd_glass_prepass, "{id:#06x}");
        }
    }

    #[test]
    fn glass_prepass_overrides_only_affect_the_amd_glass_shader() {
        let glass = "CAD3ECFDCDCF2A7D";
        for (device, default_skip) in [(0x73df, true), (0x73f0, false), (0x7550, true)] {
            for (value, label, skip) in [
                (Err(std::env::VarError::NotPresent), "absent", default_skip),
                (
                    Err(std::env::VarError::NotUnicode("bad".into())),
                    "invalid",
                    default_skip,
                ),
                (Ok("".into()), "invalid", default_skip),
                (Ok("true".into()), "invalid", default_skip),
                (Ok(" 0 ".into()), "0", true),
                (Ok(" 1 ".into()), "1", false),
            ] {
                assert_eq!(glass_override(value.clone()).1, label);
                let p = HostPolicy::detect(
                    Vendor::Amd,
                    device,
                    "",
                    false,
                    || None,
                    |key| {
                        if key == "LARP_AMD_GLASS_PREPASS" {
                            value.clone()
                        } else {
                            Err(VarError::NotPresent)
                        }
                    },
                );
                assert!(!defaults(NVIDIA, device, false).skip_glass(glass));
                assert!(!p.skip_glass("cad3ecfdcdcf2a7e"));
                assert_eq!(p.skip_glass(glass), skip);
                assert_eq!(p.skip_glass("cad3ecfdcdcf2a7d"), skip);
            }
        }
    }

    fn defaults(vendor: u32, id: u32, wine: bool) -> HostPolicy {
        HostPolicy::defaults(Vendor::from(vendor), id, "", wine, || None)
    }

    #[test]
    fn adapter_classification_is_vendor_scoped() {
        use GpuFamily::*;
        for (pci, device, name, vendor, family) in [
            (AMD, 0x73df, "RX 6700 XT", Vendor::Amd, Rdna2),
            (AMD, 0x73f0, "RX 7600M XT", Vendor::Amd, Rdna3),
            (AMD, 0x744c, "RX 7900 XT", Vendor::Amd, Rdna3),
            (AMD, 0x7550, "RX 9070 XT", Vendor::Amd, Rdna4),
            (AMD, 0x7590, "RX 9060 XT", Vendor::Amd, Rdna4),
            (AMD, 0xffff, "Blackwell", Vendor::Amd, Other),
            (NVIDIA, 0x7550, "RTX 4090", Vendor::Nvidia, Other),
            (NVIDIA, 0x73df, "GeForce RTX 5080", Vendor::Nvidia, NvidiaBlackwell),
            (0x8086, 0x73f0, "Intel Arc", Vendor::Intel, Other),
            (0x1414, 0x8c, "WARP", Vendor::Other(0x1414), Other),
        ] {
            let p = HostPolicy::defaults(Vendor::from(pci), device, name, false, || None);
            assert_eq!((p.vendor, p.device_id, p.family), (vendor, device, family));
            assert_eq!(p.vendor.id(), pci);
        }
        for id in 0..=0xffff {
            let family = GpuFamily::detect(Vendor::Amd, id, "");
            assert_eq!(family == Rdna2, emit::rdna2_device(id), "{id:#06x}");
            assert_eq!(family == Rdna4, matches!(id, 0x7550 | 0x7590), "{id:#06x}");
        }
    }

    #[test]
    fn startup_journal_follows_the_selected_adapter() {
        for pci in [AMD, NVIDIA, 0x8086, 0x1234] {
            for wine in [false, true] {
                let p = defaults(pci, 0, wine);
                assert_eq!(p.journal_startup_psos, pci == AMD && wine);
            }
        }
    }

    #[test]
    fn compaction_default_follows_the_vendor_policy_and_the_variable() {
        for (pci, id) in [
            (NVIDIA, 0x2684), (AMD, 0x73df), (AMD, 0x744c), (AMD, 0x7550),
            (AMD, 0xffff), (0x8086, 0x7550), (0x1234, 0),
        ] {
            for wine in [false, true] {
                let default = pci == NVIDIA && !wine;
                assert_eq!(defaults(pci, id, wine).compact_prebuilt_rt, default);
                for (value, expected) in [(" 1 ", true), ("0", false), ("unknown", default)] {
                    let p = HostPolicy::detect(Vendor::from(pci), id, "", wine, || None, |key| {
                        (key == "LARP_RT_COMPACT_PREBUILT").then(|| value.to_owned()).ok_or(VarError::NotPresent)
                    });
                    assert_eq!(p.compact_prebuilt_rt, expected);
                }
            }
        }
    }

    #[test]
    fn vendor_defaults_preserve_native_and_wine_paths() {
        for (pci, id, amd, nv, skip) in [
            (AMD, 0x73df, true, false, true),
            (AMD, 0x744c, true, false, false),
            (AMD, 0x7550, true, false, true),
            (AMD, 0x7590, true, false, true),
            (AMD, 0xffff, true, false, true),
            (NVIDIA, 0x2684, false, true, false),
            (0x8086, 0x7550, false, false, false),
            (0x1234, 0x73df, false, false, false),
        ] {
            for wine in [false, true] {
                let p = defaults(pci, id, wine);
                assert_eq!(p.skip_amd_glass_prepass, skip);
                assert_eq!(p.pipeline_worker_cap, amd.then_some(8));
                assert_eq!(
                    p.compiler_guard,
                    amd && !wine && cfg!(all(windows, target_env = "msvc", target_arch = "x86_64"))
                );
                assert_eq!(p.probe_large_heap, !wine && !amd);
                assert_eq!(p.tiled_alias_allowed, !wine && !amd);
                assert_eq!(p.static_sampler_order_nvidia, nv && !wine);
                assert_eq!(p.adaptive_driver_cache, nv && !wine);
                assert!(!p.shadow_od);
                for flag in [
                    p.bvh_fences,
                    p.radeon_descriptor_holds,
                    p.cbv_stride_word,
                    p.drop_unbuilt_rt,
                    p.keep_blas_compaction,
                    p.tiles_after_copies,
                ] {
                    assert_eq!(flag, amd);
                }
                for flag in [
                    p.limit_pager_budget,
                    p.whole_buffers,
                    p.keep_updatable_rt_whole,
                    p.order_rt_position_copies,
                ] {
                    assert_eq!(flag, nv && wine);
                }
            }
        }
    }

    #[test]
    fn overrides_keep_their_individual_parsing_rules() {
        let p = HostPolicy::detect(
            Vendor::Amd,
            0x7550,
            "",
            false,
            || None,
            |key| {
                Ok(match key {
                    "LARP_TILES_AFTER_COPIES" => "off",
                    "LARP_DROP_UNBUILT_RT" => "off",
                    "LARP_COMPILER_GUARD" => "FALSE",
                    "LARP_WINE_NO_SPARSE" => "false",
                    "LARP_UNCAPPED_VIEWS" => " 1 ",
                    _ => "",
                }
                .to_owned())
            },
        );
        assert!(p.tiles_after_copies && p.whole_buffers && p.probe_large_heap);
        assert!(!p.drop_unbuilt_rt && !p.compiler_guard);
        let nv = HostPolicy::detect(
            Vendor::Nvidia,
            0,
            "",
            true,
            || None,
            |key| {
                assert_ne!(key, "LARP_AMD_GLASS_PREPASS");
                Ok(" 0 ".to_owned())
            },
        );
        assert!(!nv.whole_buffers && nv.limit_pager_budget);
    }

    #[test]
    fn selection_publishes_once_even_after_an_early_probe() {
        // Isolate process-global translator settings from other library tests.
        const CHILD: &str = "TEST_VENDOR_POLICY_CHILD";
        let Ok(index) = std::env::var(CHILD) else {
            for i in 0..4 {
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "vendor::tests::selection_publishes_once_even_after_an_early_probe",
                    ])
                    .env(CHILD, i.to_string())
                    .env("LARP_BVH_FENCES", "0")
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&result.stdout);
                assert!(
                    result.status.success() && stdout.contains("1 passed"),
                    "child {i}: {stdout}\n{}",
                    String::from_utf8_lossy(&result.stderr)
                );
            }
            return;
        };
        let (vendor, device) =
            [(AMD, 0x73df), (AMD, 0x7550), (NVIDIA, 0x2684), (0x8086, 0x7550)][index.parse::<usize>().unwrap()];
        assert_eq!(policy().vendor, Vendor::Other(0));
        assert!(!policy().journal_startup_psos);
        let selected = init(vendor, device, "", Some(32), || None);
        assert!(std::ptr::eq(selected, policy()));
        assert!(std::ptr::eq(selected, init(0, 0, "", Some(64), || panic!())));
        assert_eq!(selected.vendor, Vendor::from(vendor));
        assert_eq!(selected.journal_startup_psos, vendor == AMD && crate::host::on_wine());
        assert_eq!(emit::host_nvidia(), vendor == NVIDIA);
        assert_eq!(emit::host_is_amd(), vendor == AMD);
        assert_eq!(emit::host_is_rdna2(), selected.family == GpuFamily::Rdna2);
        assert_eq!(emit::host_max_wave(), 32);
        assert!(!selected.bvh_fences);
    }

    // Skip indented test bodies, resuming at the next item even when a test
    // appears in the middle of a production module.
    fn production_lines(source: &str) -> impl Iterator<Item = (usize, &str)> {
        let mut test_attr = false;
        let mut test_indent = None;
        source.lines().enumerate().filter_map(move |(i, line)| {
            let code = line.split("//").next().unwrap().trim_end();
            let trimmed = code.trim_start();
            let indent = code.len() - trimmed.len();
            if trimmed.is_empty() || test_indent.is_some_and(|start| indent > start) {
                return None;
            }
            test_indent = None;
            if trimmed.starts_with("#[") {
                test_attr |= matches!(trimmed, "#[test]" | "#[cfg(test)]");
            } else if std::mem::take(&mut test_attr) {
                if trimmed.ends_with('{') {
                    test_indent = Some(indent);
                }
                return None;
            }
            Some((i + 1, trimmed))
        })
    }

    fn policy_violation<'a>(
        file: &str,
        source: &'a str,
        exceptions: &mut Vec<(&str, &str)>,
    ) -> Option<(usize, &'a str)> {
        let mut previous = "";
        for (number, line) in production_lines(source) {
            if let Some(index) = exceptions.iter().position(|&pair| pair == (file, line)) {
                exceptions.swap_remove(index);
                previous = "";
                continue;
            }
            // Match identifiers across whitespace and line breaks, including
            // unqualified imports of the translator's host selectors.
            for word in line
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .filter(|s| !s.is_empty())
            {
                let forbidden = matches!(
                    word,
                    "host_amd" | "host_is_amd" | "host_nvidia" | "host_rdna2" | "host_is_rdna2" | "rdna2_device"
                ) || word.starts_with("set_host_")
                    || matches!(
                        (previous, word),
                        ("vendor", "AMD" | "NVIDIA" | "INTEL") | ("Vendor", "Amd" | "Nvidia" | "Intel")
                    )
                    || word
                        .strip_prefix("0x")
                        .or_else(|| word.strip_prefix("0X"))
                        .is_some_and(|hex| {
                            let digits = hex.split(['u', 'i']).next().unwrap().replace('_', "");
                            matches!(u32::from_str_radix(&digits, 16), Ok(AMD | NVIDIA | INTEL))
                        });
                if forbidden {
                    return Some((number, word));
                }
                previous = word;
            }
        }
        None
    }

    #[test]
    fn policy_lint_rejects_direct_vendor_checks() {
        for source in [
            "0x10de",
            "0X10DE",
            "0x10_Deu32",
            "0x1002",
            "0X1002",
            "0x8086",
            "0X8086",
            "emit::rdna2_device(id)",
            "crate::vendor::AMD",
            "crate::vendor::NVIDIA",
            "crate::vendor::INTEL",
            "Vendor::Amd",
            "Vendor::Nvidia",
            "Vendor::Intel",
            "crate::vendor::Vendor::\n    Amd",
        ] {
            assert!(policy_violation("other.rs", source, &mut vec![]).is_some(), "{source}");
        }
        let source = "#[test]\nfn check() {\n    let _ = Vendor::Intel;\n}\n0x10020\nVendor::Amd";
        assert_eq!(policy_violation("other.rs", source, &mut vec![]), Some((6, "Amd")));
        let mut exceptions = vec![("dxgi.rs", "vendor: crate::vendor::AMD,")];
        let duplicate = "vendor: crate::vendor::AMD,\nvendor: crate::vendor::AMD,";
        assert_eq!(
            policy_violation("dxgi.rs", duplicate, &mut exceptions),
            Some((2, "AMD"))
        );
    }

    #[test]
    fn only_vendor_module_selects_host_policy() {
        use std::{fs, path::Path};
        // Each exact exception can occur only once.
        let mut exceptions = vec![
            // v072_cache_compat pins the translation settings, manifest mirror,
            // sampler LUID verification and replacement identity check.
            ("shader_cache.rs", "if larp_shader::emit::host_is_amd() {"),
            (
                "shader_cache.rs",
                "hash.update(&[larp_shader::emit::host_is_rdna2() as u8]);",
            ),
            (
                "shader_cache.rs",
                "hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);",
            ),
            (
                "pipeline/manifest.rs",
                "hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);",
            ),
            ("pipeline/samplers.rs", ".is_ok_and(|d| d.VendorId == 0x10de)"),
            ("shader_replace.rs", "larp_shader::emit::host_is_amd(),"),
            // Guest adapter identity, candidate selection and device setup.
            ("dxgi.rs", "vendor: crate::vendor::AMD,"),
            (
                "host.rs",
                "if crate::vendor::Vendor::from(vendor) == crate::vendor::Vendor::Nvidia {",
            ),
            (
                "host.rs",
                "if crate::vendor::Vendor::from(desc.VendorId) != crate::vendor::Vendor::Amd",
            ),
            ("host.rs", "if policy.vendor == crate::vendor::Vendor::Nvidia {"),
            // Vendor-specific SDK eligibility and replay adapter verification.
            (
                "dlss.rs",
                "if crate::vendor::policy().vendor != crate::vendor::Vendor::Nvidia {",
            ),
            ("dlss/nr/runtime.rs", "if vendor != Vendor::Nvidia || wine {"),
            (
                "reflex.rs",
                "if crate::vendor::policy().vendor != crate::vendor::Vendor::Nvidia {",
            ),
            (
                "sharpen/replay/telemetry.rs",
                "if crate::vendor::Vendor::from(desc.VendorId) == crate::vendor::Vendor::Nvidia {",
            ),
        ];
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut dirs = vec![root.clone()];
        while let Some(dir) = dirs.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                    continue;
                }
                if !path.extension().is_some_and(|e| e == "rs") || path == root.join("vendor.rs") {
                    continue;
                }
                let file = path.strip_prefix(&root).unwrap().to_str().unwrap().replace('\\', "/");
                if matches!(file.as_str(), "framewarp/field/tests.rs" | "host/wait_test_support.rs") {
                    continue;
                }
                let source = fs::read_to_string(&path).unwrap();
                if let Some((number, word)) = policy_violation(&file, &source, &mut exceptions) {
                    panic!("{file}:{number}: use crate::vendor for {word}");
                }
            }
        }
        assert!(exceptions.is_empty(), "stale policy exceptions: {exceptions:?}");
    }
}
