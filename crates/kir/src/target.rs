#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Language {
    Cuda,
    Wgsl,
    Hip,
    Msl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Feature {
    WarpShuffle,
    CpAsync,
    Mma16816,
    Tma,
    Subgroups,
    ShaderF16,
    Fp8Mma,
    BlockScaledFp4,
    CoopMatrix,
    SimdgroupMatrix,
    NeuralAccel,
}

const FEATURES: [Feature; 11] = [
    Feature::WarpShuffle,
    Feature::CpAsync,
    Feature::Mma16816,
    Feature::Tma,
    Feature::Subgroups,
    Feature::ShaderF16,
    Feature::Fp8Mma,
    Feature::BlockScaledFp4,
    Feature::CoopMatrix,
    Feature::SimdgroupMatrix,
    Feature::NeuralAccel,
];

const CUDA_MAX_REGS: u32 = 255;
pub const CUDA_MAX_HEAD_DIM: u32 = 0x100;
const CUDA_STATIC_SMEM_PER_BLOCK: u32 = 48 * 1024;
const CUDA_REGS_PER_SM: u32 = 64 * 1024;
pub const CUDA_GRID_DIM: u32 = 0xffff;
pub const SMEM_RESERVED_PER_BLOCK: u32 = 1024;
pub const FAKE_DEVICE: &str = "the named test target, not a device query";
pub const QUERIED_DEVICE: &str = "read from the CUDA device attributes";
pub const NEURAL_ACCEL_FAMILY: u32 = 10;
pub const MSL_SIMD_WIDTH: u32 = 32;
pub const MSL_MAX_THREADS: u32 = 1024;
pub const MSL_CUDA_ONLY: [Feature; 5] = [Feature::Mma16816, Feature::CpAsync, Feature::Tma, Feature::Fp8Mma, Feature::BlockScaledFp4];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub language: Language,
    pub compute_capability: (u32, u32),
    pub arch_specific: bool,
    pub sm_count: u32,
    pub warp_size: u32,
    pub max_threads: u32,
    pub smem_limit: u32,
    pub max_grid_dim: u32,
    pub workgroup_bytes: u32,
    pub features: u32,
    pub graphs: bool,
    pub pdl: bool,
    pub max_regs: u32,
    pub smem_static: u32,
    pub smem_reserved: u32,
    pub regs_per_sm: u32,
    pub source: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCaps {
    pub sm_count: u32,
    pub max_threads: u32,
    pub warp_size: u32,
    pub smem_optin: u32,
    pub smem_static: u32,
    pub smem_reserved: u32,
    pub regs_per_sm: u32,
    pub regs_per_thread: u32,
}

fn bit(f: Feature) -> u32 {
    1 << f as u32
}

impl Target {
    pub fn cuda(cc_major: u32, cc_minor: u32, sm_count: u32, smem_limit: u32) -> Target {
        let cc = cc_major * 10 + cc_minor;
        let mut features = bit(Feature::WarpShuffle);
        if cc >= 80 {
            features |= bit(Feature::CpAsync) | bit(Feature::Mma16816) | bit(Feature::ShaderF16);
        }
        if cc >= 89 {
            features |= bit(Feature::Fp8Mma);
        }
        if cc >= 90 {
            features |= bit(Feature::Tma);
        }
        if cc_major == 12 {
            features |= bit(Feature::BlockScaledFp4);
        }
        Target {
            language: Language::Cuda,
            compute_capability: (cc_major, cc_minor),
            arch_specific: false,
            sm_count,
            warp_size: 32,
            max_threads: 1024,
            smem_limit,
            max_grid_dim: CUDA_GRID_DIM,
            workgroup_bytes: smem_limit,
            features,
            graphs: true,
            pdl: cc >= 90,
            max_regs: CUDA_MAX_REGS,
            smem_static: CUDA_STATIC_SMEM_PER_BLOCK.min(smem_limit),
            smem_reserved: SMEM_RESERVED_PER_BLOCK,
            regs_per_sm: CUDA_REGS_PER_SM,
            source: FAKE_DEVICE,
        }
    }

    pub fn with_caps(self, c: DeviceCaps) -> Target {
        Target {
            sm_count: c.sm_count,
            max_threads: c.max_threads,
            warp_size: c.warp_size,
            smem_limit: c.smem_optin,
            smem_static: c.smem_static,
            smem_reserved: c.smem_reserved,
            regs_per_sm: c.regs_per_sm,
            max_regs: c.regs_per_thread,
            source: QUERIED_DEVICE,
            ..self
        }
    }

    pub fn static_smem_budget(&self, used: u32) -> u32 {
        self.smem_static.saturating_sub(used)
    }

    pub fn smem_fact(&self) -> String {
        format!("{} bytes of static shared memory per block, {}", self.smem_static, self.source)
    }

    pub fn sm_120() -> Target {
        Target::cuda(12, 0, 188, 99 * 1024)
    }

    pub fn sm_80() -> Target {
        Target::cuda(8, 0, 108, 163 * 1024)
    }

    pub fn max_grid_span(&self) -> u32 {
        self.max_grid_dim.saturating_mul(self.max_threads)
    }

    pub fn flash_coop_sbuf_bytes(&self, head_dim: u32) -> Option<u32> {
        if !self.has(Feature::CoopMatrix) {
            return None;
        }
        let lanes = self.max_threads;
        let rows = crate::wgsl::FLASH_COOP_QUERIES / 8;
        let score = rows.saturating_mul(lanes);
        let partial = 4 * rows.saturating_mul(head_dim.div_ceil(8)).saturating_mul(8);
        let need = score.max(partial).saturating_mul(4);
        (need <= self.workgroup_bytes && head_dim <= self.max_head_dim()).then_some(need)
    }

    pub fn element_span(&self) -> u32 {
        match self.language {
            Language::Wgsl => self.max_grid_span(),
            _ => u32::MAX,
        }
    }

    pub fn wgpu(max_threads: u32, smem_limit: u32) -> Target {
        Target::wgpu_grid(max_threads, smem_limit, CUDA_GRID_DIM)
    }

    pub fn wgpu_grid(max_threads: u32, smem_limit: u32, max_grid_dim: u32) -> Target {
        Target {
            language: Language::Wgsl,
            compute_capability: (0, 0),
            arch_specific: false,
            sm_count: 0,
            warp_size: 1,
            max_threads,
            smem_limit,
            max_grid_dim: max_grid_dim,
            workgroup_bytes: smem_limit,
            features: 0,
            graphs: false,
            pdl: false,
            max_regs: u32::MAX,
            smem_static: smem_limit,
            smem_reserved: 0,
            regs_per_sm: u32::MAX,
            source: FAKE_DEVICE,
        }
    }

    pub fn wgpu_baseline() -> Target {
        Target::wgpu_grid(256, 16 * 1024, CUDA_GRID_DIM)
    }

    pub fn hip(gfx_major: u32, gfx_minor: u32, compute_units: u32, smem_limit: u32) -> Target {
        Target {
            language: Language::Hip,
            compute_capability: (gfx_major, gfx_minor),
            arch_specific: false,
            sm_count: compute_units,
            warp_size: 32,
            max_threads: 1024,
            smem_limit,
            max_grid_dim: CUDA_GRID_DIM,
            workgroup_bytes: smem_limit,
            features: bit(Feature::WarpShuffle) | bit(Feature::ShaderF16),
            graphs: false,
            pdl: false,
            max_regs: u32::MAX,
            smem_static: smem_limit,
            smem_reserved: 0,
            regs_per_sm: u32::MAX,
            source: FAKE_DEVICE,
        }
    }

    pub fn gfx1152() -> Target {
        Target::hip(11, 52, 4, 64 * 1024)
    }

    pub fn apple(family: u32, cores: u32, smem_limit: u32, features: u32) -> Target {
        Target {
            language: Language::Msl,
            compute_capability: (family, 0),
            arch_specific: false,
            sm_count: cores,
            warp_size: MSL_SIMD_WIDTH,
            max_threads: MSL_MAX_THREADS,
            smem_limit,
            max_grid_dim: CUDA_GRID_DIM,
            workgroup_bytes: smem_limit,
            features,
            graphs: false,
            pdl: false,
            max_regs: u32::MAX,
            smem_static: smem_limit,
            smem_reserved: 0,
            regs_per_sm: u32::MAX,
            source: FAKE_DEVICE,
        }
    }

    pub fn apple_features(family: u32) -> u32 {
        let base = bit(Feature::Subgroups) | bit(Feature::ShaderF16) | bit(Feature::SimdgroupMatrix);
        if family >= NEURAL_ACCEL_FAMILY { base | bit(Feature::NeuralAccel) } else { base }
    }

    pub fn gfx_name(&self) -> Option<String> {
        (self.language == Language::Hip).then(|| format!("gfx{}{:02}", self.compute_capability.0, self.compute_capability.1))
    }

    pub fn named(name: &str) -> Option<Target> {
        match name {
            "sm_120" => Some(Target::sm_120()),
            "sm_80" => Some(Target::sm_80()),
            "wgpu" => Some(Target::wgpu_baseline().with_subgroups(32).with_feature(Feature::ShaderF16)),
            "wgpu-nosubgroups" => Some(Target::wgpu_baseline()),
            "gfx1152" => Some(Target::gfx1152()),
            "gfx1100" => Some(Target::hip(11, 0, 48, 64 * 1024)),
            "apple7" => Some(Target::apple(7, 16, 32 * 1024, Target::apple_features(7))),
            "apple10" => Some(Target::apple(10, 16, 32 * 1024, Target::apple_features(10))),
            _ => None,
        }
    }

    pub fn without_feature(mut self, f: Feature) -> Target {
        self.features &= !bit(f);
        self
    }

    pub fn with_feature(mut self, f: Feature) -> Target {
        self.features |= bit(f);
        self
    }

    pub fn with_subgroups(mut self, size: u32) -> Target {
        self.warp_size = size;
        self.with_feature(Feature::Subgroups)
    }

    pub fn has(&self, f: Feature) -> bool {
        self.features & bit(f) != 0
    }

    pub fn smem_per_sm(&self) -> u32 {
        self.smem_limit + self.smem_reserved
    }

    pub fn smem_reserved_per_block(&self) -> u32 {
        self.smem_reserved
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.language != Language::Msl {
            return Ok(());
        }
        let family = self.compute_capability.0;
        if self.warp_size != MSL_SIMD_WIDTH {
            return Err(format!("apple{family}: simdgroup width {} is not {MSL_SIMD_WIDTH}", self.warp_size));
        }
        if self.max_threads > MSL_MAX_THREADS {
            return Err(format!("apple{family}: {} threads per threadgroup exceeds the Metal limit {MSL_MAX_THREADS}", self.max_threads));
        }
        if let Some(f) = MSL_CUDA_ONLY.into_iter().find(|f| self.has(*f)) {
            return Err(format!("apple{family}: {f:?} is a CUDA feature with no MSL form"));
        }
        if self.has(Feature::NeuralAccel) && family < NEURAL_ACCEL_FAMILY {
            return Err(format!("apple{family}: NeuralAccel needs Apple family {NEURAL_ACCEL_FAMILY} or later"));
        }
        Ok(())
    }

    pub fn check_msl(&self, kernel: &str, threads: u32, smem_bytes: u32, needs: &[Feature]) -> Result<(), String> {
        if self.language != Language::Msl {
            return Ok(());
        }
        self.validate().map_err(|e| format!("{kernel}: {e}"))?;
        let family = self.compute_capability.0;
        if let Some(f) = needs.iter().find(|f| MSL_CUDA_ONLY.contains(f)) {
            return Err(format!("{kernel}: needs {f:?}, a CUDA feature with no MSL form"));
        }
        if needs.contains(&Feature::NeuralAccel) && family < NEURAL_ACCEL_FAMILY {
            return Err(format!("{kernel}: needs NeuralAccel, which Apple family {family} lacks (family {NEURAL_ACCEL_FAMILY} or later)"));
        }
        if threads > MSL_MAX_THREADS {
            return Err(format!("{kernel}: {threads} threads exceed the Metal threadgroup limit {MSL_MAX_THREADS}"));
        }
        let simdgroup = needs.iter().any(|f| matches!(f, Feature::WarpShuffle | Feature::Subgroups | Feature::SimdgroupMatrix | Feature::NeuralAccel));
        if simdgroup && !threads.is_multiple_of(MSL_SIMD_WIDTH) {
            return Err(format!("{kernel}: {threads} threads are not a multiple of the simdgroup width {MSL_SIMD_WIDTH}"));
        }
        if smem_bytes > self.smem_limit {
            return Err(format!("{kernel}: {smem_bytes} bytes of threadgroup memory exceeds the limit {}", self.smem_limit));
        }
        Ok(())
    }

    pub fn max_head_dim(&self) -> u32 {
        match self.language {
            Language::Wgsl => crate::ops::WGPU_MAX_HEAD_DIM,
            Language::Cuda | Language::Hip => CUDA_MAX_HEAD_DIM,
            Language::Msl => self.smem_limit.saturating_sub(self.smem_reserved_per_block()) / (crate::msl_flash::SIMD_WIDTH as u32),
        }
    }

    pub fn flash_head_dim(&self, head_dim: u32) -> bool {
        self.flash_smem_bytes(head_dim) <= self.workgroup_bytes && head_dim <= self.max_head_dim()
    }

    pub fn vision_head_dim(&self) -> u32 {
        crate::vision::FLASH_BQ.max(1)
    }

    pub fn flash_smem_bytes(&self, head_dim: u32) -> u32 {
        let (q, k) = (crate::msl_flash::QUERIES as u32, crate::msl_flash::KEYS as u32);
        let tile = q.max(k).saturating_mul(head_dim);
        let probs = crate::msl_flash::SIMDGROUPS as u32 * 8 * k;
        let rows = crate::msl_flash::SIMDGROUPS as u32 * 8;
        (tile + probs + rows) * 4
    }

    pub fn linear_head_dim(&self, head_dim: u32) -> bool {
        match self.language {
            Language::Cuda => head_dim != 0 && head_dim <= self.max_head_dim(),
            _ => false,
        }
    }

    pub fn describe(&self) -> String {
        let features: Vec<String> = FEATURES.into_iter().filter(|f| self.has(*f)).map(|f| format!("{f:?}")).collect();
        format!(
            "target {:?} cc={}.{}{} sms={} warp={} threads={} smem={} grid={} graphs={} pdl={} features=[{}]",
            self.language,
            self.compute_capability.0,
            self.compute_capability.1,
            if self.arch_specific { "a" } else { "" },
            self.sm_count,
            self.warp_size,
            self.max_threads,
            self.smem_limit,
            self.max_grid_dim,
            self.graphs,
            self.pdl,
            features.join(",")
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockSum {
    WarpShuffle,
    Subgroup,
    SharedTree,
}

impl BlockSum {
    pub fn for_target(t: &Target) -> BlockSum {
        match t.language {
            Language::Cuda | Language::Hip => BlockSum::WarpShuffle,
            Language::Wgsl if t.has(Feature::Subgroups) => BlockSum::Subgroup,
            Language::Wgsl => BlockSum::SharedTree,
            Language::Msl => BlockSum::Subgroup,
        }
    }

    pub fn needs(self) -> &'static [Feature] {
        match self {
            BlockSum::WarpShuffle => &[Feature::WarpShuffle],
            BlockSum::Subgroup => &[Feature::Subgroups],
            BlockSum::SharedTree => &[],
        }
    }

    pub fn scratch_bytes(self, language: Language, threads: u32) -> u32 {
        match (self, language) {
            (BlockSum::WarpShuffle, _) => 32 * 4,
            (BlockSum::Subgroup, Language::Msl) => threads.div_ceil(MSL_SIMD_WIDTH) * 4,
            (BlockSum::Subgroup | BlockSum::SharedTree, _) => threads * 4,
        }
    }

    pub fn fits(self, language: Language) -> bool {
        match self {
            BlockSum::WarpShuffle => matches!(language, Language::Cuda | Language::Hip),
            BlockSum::Subgroup | BlockSum::SharedTree => matches!(language, Language::Wgsl | Language::Msl),
        }
    }
}
