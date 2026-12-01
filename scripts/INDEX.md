# Script catalogue

One script per job. Run from the repository root: `.venv/bin/python scripts/<folder>/<script>.py` (stages and options in
each script's header). The registrations in `docs/analysis_plan.md` cite scripts by their flat name (`scripts/<script>.py`);
the file is in the folder listed here.

## `scripts/acquisition/`: Data acquisition: fetch, reduce to extracts, write manifests (sha256 + source URL)

| Script | What it does |
|---|---|
| `fetch_airs_olr.py` | AIRS v7 L3 monthly (AIRS3STM 7.0) OLR by orbit node, via Earthdata cloud OPeNDAP (G101). Fields: OLR_A, OLR_D, ClrOLR_A, ClrOLR_D (W m-2) and OLR_A_ct, OLR_D... |
| `fetch_bsrn.py` | BSRN station-month radiation (PANGAEA, owner's token in .env as PANGAEA_TOKEN) -> monthly means of SWD (global shortwave down, W m-2, 24-h mean over the minu... |
| `fetch_calipso.py` | Extract CALIOP cloud-phase sample counts from CALIPSO Lidar L3 Cloud Occurrence V2-00 monthly granules (G12). Collection CAL_LID_L3_Cloud_Occurrence-Standard... |
| `fetch_cams_eac4.py` | Fetch CAMS EAC4 monthly means (ADS) for the aerosol cross-checks (roadmap G3) and above-cloud absorbing aerosol. Single levels: total, sulphate, black-carbon... |
| `fetch_chl.py` | Extract monthly Aqua MODIS chlorophyll-a (OB.DAAC L3m, R2022.0, 9 km) as 1-degree means of log10(chl) (G15: DMS / marine biogenic aerosol proxy). CMR collect... |
| `fetch_clara.py` | Acquire CM SAF CLARA-A3 (AVHRR) monthly cloud fraction from the Copernicus CDS and keep it at 1 degree. Source: CDS `satellite-cloud-properties`, product_fam... |
| `fetch_cloudsat.py` | CloudSat R05 granules (CloudSat DPC, SFTP with the owner's account and key) -> daily daytime ocean band statistics; granules deleted after reduction (raw HDF... |
| `fetch_cmip6_ccf2d.py` | G23 fetch: monthly 2-D fields of the CMIP6 models of G20's ssp245 sample, for the perfect-model test of the CCF reconstruction. (pre-registered in docs/analy... |
| `fetch_cmip6_dccf.py` | G62 fetch (docs/analysis_plan.md, "G62", 2026-11-18T12:09:30Z): CMIP6 change of the six meteorological cloud-controlling factors per kelvin of global warming... |
| `fetch_cmip6_zonal.py` | G20 fetch: zonal-mean (latitude x month) TOA SW fluxes of CMIP6 models, from the Pangeo CMIP6 Google Cloud archive. (pre-registered in docs/analysis_plan.md,... |
| `fetch_cuon.py` | Extract 700 hPa radiosonde temperatures and their homogenisation adjustments from CUON (G6b). CUON (Copernicus Comprehensive Upper-air Observation Network, C... |
| `fetch_earthcare.py` | Extract EarthCARE BBR unfiltered solar radiances (BM-RAD L2B, ESA MAAP) on the days of the CERES SSF extracts (G1f). Collection EarthCAREL2Validated_MAAP, pr... |
| `fetch_era5_eddy.py` | Fetch 6-hourly ERA5 fields for the SH storm-track (baroclinic activity) predictor of G9. 850 hPa meridional wind (v850; primary: band-pass 2-6 day variance v... |
| `fetch_era5_lsm.py` | Fetch the ERA5 land-sea mask (time-invariant) at 0.25 deg. Output: data/raw/era5_invariant/era5_lsm.nc |
| `fetch_era5_monthly.py` | Fetch ERA5 monthly means for cloud-controlling factors on the CERES 1-degree grid (cell centres x.5). Single levels: SST, skin T, 2 m T, 2 m dewpoint, surfac... |
| `fetch_extract.py` | Fetch monthly granules from Earthdata and keep compact extracts only. Full granules (MODIS MxD08_M3 ~360 MB, CERES FBCT ~66 MB, MERRA-2 M2TMNXAER ~80 MB) do ... |
| `fetch_g51_ceres_fp.py` | G51 (docs/analysis_plan.md, "# G51"): CERES SSF Ed4A footprints (Aqua FM3, Terra FM1) near ScaRaB-3 Level-2 footprints. For each day with a ScaRaB footprint ... |
| `fetch_gerb.py` | Acquire GERB L2 ARG shortwave data for the SSF sample days (15th of each month) and keep only the values collocated with the stored CERES SSF footprints (dar... |
| `fetch_gruan.py` | GRUAN reference-network temperature profiles (C3S GDP v2: RS92, RS-11G) from the CDS, month by month, reduced to the 1-5 km segment of each sounding (for int... |
| `fetch_iap_ohc.py` | IAPv4.2 ocean heat content anomaly (Cheng et al., IAP/CAS), global monthly series 0-100 ... 0-6000 m, for the multi-product ocean-heat comparison of G1d (Hak... |
| `fetch_jra3q.py` | JRA-3Q monthly means (NCAR GDEX d640002, JMA) for the EIS member of the Ceppi et al. 2026 reproduction (roadmap G5). Fields (EIS as in Zelinka's calc_EIS.py:... |
| `fetch_merra2_levels.py` | MERRA-2 M2IMNPASM monthly temperature at 850, 700, 500, 300, 200, 100 and 50 hPa, 60S-60N (G99). The full monthly granules are 1.1 GB each, so this script as... |
| `fetch_merra2_so4_910.py` | MERRA-2 sulphate mass concentration at 910 hPa, monthly (the MERRA-2 log(s) predictor of Wall et al. 2022 and Ceppi et al. 2026; roadmap G5). RECONSTRUCTION:... |
| `fetch_misr.py` | Acquire MISR MIL2TCAL v002 orbits for the Terra SSF sample days (15th of each month, 2003-2022) and keep only the values collocated with the stored Terra foo... |
| `fetch_opendap_m3.py` | MYD08_M3 variable subsets through LAADS OPeNDAP (Earthdata token) -> the same 1-degree extract files as fetch_extract.py MYD08_M3I, but transferring only the... |
| `fetch_public_series.py` | Fetch small public time series used in the EEI bound (roadmap G1d) and the energy-budget step (G2). Sources (public, no token), each into data/raw/<dir>/ wit... |
| `fetch_rss_mw.py` | Fetch Remote Sensing Systems monthly passive-microwave cloud-liquid-water maps for G26 (anonymous HTTPS, no credentials). Sensors -> data/raw/rss_mw/<sensor>... |
| `fetch_scarab.py` | Acquire ScaRaB-3 (Megha-Tropiques) Level-2B 1.0 deg orbit files from ICARE and keep only the valid cells. Source: ICARE archive SCARAB/MT1_L2B-FLUX-SCASL1A2_... |
| `fetch_scarab_l2fp.py` | Acquire ScaRaB-3 (Megha-Tropiques) Level-2 FOOTPRINT orbit files from ICARE for G51 (docs/analysis_plan.md, "# G51"). Source: ICARE archive SCARAB/MT1_L2-FLU... |
| `fetch_ssf_allfp.py` | G55 acquisition: all daytime ocean CERES SSF Ed4A footprints (Terra-FM1 / Aqua-FM3 with MODIS) in 40-60 S, 20 S-20 N and 40-60 N, with the six MODIS radiance... |

## `scripts/reproductions/`: Stage 0 reproductions of published results, and the decompositions built on them

| Script | What it does |
|---|---|
| `g2_split.py` | G2 (pre-registered in docs/analysis_plan.md, 2026-10-30 18:16 UTC, commit d57e7d7): conditional forcing/feedback split of the 2003-2022 absorbed-SW trend, an... |
| `g5_ccf_ensemble.py` | G5: reproduce the 40-member ridge CCF reconstruction of Ceppi et al. 2026 (ACP 26:4153) on the Stage 0c target. Pre-registered in docs/analysis_plan.md (2026... |
| `g5_split.py` | G5 split stage: amount / optical-depth splits of the Stage 0c SWCRE_low trend (definitions fixed in docs/analysis_plan.md, "G5 split stage", 2026-10-31, befo... |
| `g88_forced_unforced.py` | G88 (docs/analysis_plan.md, pre-registered 2026-11-25; sha256 in docs/prereg_hashes.txt): Ceppi et al. (2026)'s decomposition of the CCF-reconstructed low-cl... |
| `stage0a_eei_trends.py` | Stage 0a: reproduce published CERES EBAF Ed4.2 energy-imbalance trends. Targets (docs/analysis_plan.md, Stage 0): Ceppi et al. 2026 ACP: global EEI trend 0.4... |
| `stage0b_nd_trend.py` | Stage 0b: reproduce the Aqua-MODIS droplet-number trend of Yuan et al. 2026 (NatComm 17:6322). Target: ocean-mean N_d trend -2.95 +- 0.23 cm-3 dec-1 (95%), o... |
| `stage0b_swap.py` | Stage 0b-swap: locate the camp disagreement (sensitivity s vs aerosol change dX), pre-registered in docs/analysis_plan.md (Stage 0b; implementation fixed 202... |
| `stage0c_diag_decomposition.py` | Stage 0c diagnosis: what part of the CERES-FBCT low-cloud SW CRE trend is cloud amount vs per-type brightness? Why: Ceppi et al. 2026 state that "nearly all ... |
| `stage0c_swcre_low.py` | Stage 0c: reproduce the CERES-FBCT low-cloud SW CRE trend of Ceppi et al. 2026 (ACP 26:4153). Target: SWCRE_low trend 0.22 +- 0.07 W m-2 dec-1 (1 sigma), Jul... |

## `scripts/low_cloud_dimming/`: Phase 1 and G1/G4: the fixed-optical-depth low-cloud dimming, its instrument tests and aerosol natural experiments

| Script | What it does |
|---|---|
| `g1b_misr_test.py` | G1b and G1b-NH (pre-registered in docs/analysis_plan.md, 2026-10-30; G1b-NH 17:48 UTC, commit f7fc6b7): the MODIS and CERES legs of the fixed-tau low-cloud d... |
| `g1c_gerb_test.py` | G1c: is the fixed-tau low - DCC dimming seen by GERB, an independently calibrated broadband radiometer? (pre-registered in docs/analysis_plan.md, 2026-10-30,... |
| `g1d_stakes.py` | G1d (pre-registered in docs/analysis_plan.md, 2026-10-30 16:20 UTC, commit b56302e): what a radiance-dependent CERES error delta(L) = c (1 - L/L_DCC) (the on... |
| `g1f_earthcare.py` | G1f: is CERES FM6's low - DCC radiance contrast confirmed by EarthCARE's BBR? (pre-registered in docs/analysis_plan.md, 2026-11-04 08:12 UTC; text sha256 in ... |
| `g1g_shape_test.py` | G1g + G1h: shape test of the fixed-tau low-cloud dimming (pre-registered in docs/analysis_plan.md, 2026-10-30 13:17 UTC, commit eaa230a). Which mechanism's p... |
| `g1i_invariance.py` | G1i (pre-registered in docs/analysis_plan.md, 2026-10-30 16:53 UTC, commit d24f3ad): is the amplitude c of the radiance-dependent fixed-tau low-cloud dimming... |
| `g1j_misr_scene.py` | G1j (pre-registered in docs/analysis_plan.md, 2026-10-31 01:22 UTC, commit dfc394a): the two ambiguities G1b leaves. (a) MISR-defined scenes: G1b's low and D... |
| `g4_posthoc_intau.py` | G4 Stage 2, POST-HOC (labelled; added 2026-10-30 after the Stage 2 result): how much of the IMO2020 corridor change in fixed-type low-cloud albedo (Y2) is a ... |
| `g4_stage1_power.py` | G4 Stage 1, re-scoped (pre-registered in docs/analysis_plan.md, 2026-10-30 17:54 UTC, commit 678a3a7): noise and predicted effect sizes of the natural experi... |
| `g4_stage2_imo2020.py` | G4 Stage 2, E1 IMO2020 (pre-registered in docs/analysis_plan.md, 2026-10-30 18:03 UTC, commit e81b886). DiD (corridor minus control, event Jan 2020 - Dec 202... |
| `g4_stage2_redsea.py` | G4 Stage 2, E2 Red Sea re-routing (pre-registered in docs/analysis_plan.md, 2026-10-30 18:03 UTC, commit e81b886). SE Atlantic corridor/control as E1. Event ... |
| `p1a_t1_instrument_independence.py` | P1-A T1: does an independent instrument system show the same fixed-tau darkening? Same decomposition (scripts/stage0c_diag_decomposition.decompose) applied s... |
| `p1a_t2_fbct_vs_ebaf.py` | P1-A T2: is the FBCT all-sky SW record consistent with CERES EBAF Ed4.2.1 over the same cells and months? FBCT fluxes are daytime means, EBAF fluxes are 24-h... |
| `p1a_t3_droplet_size.py` | P1-A T3: how much of the low-cloud fixed-tau darkening can larger droplets explain? Pre-registered (docs/analysis_plan.md P1-A): estimate dR_b/dr_e at fixed ... |
| `p1a_t3_robustness.py` | P1-A T3 robustness — POST-HOC (added after seeing the T3 result; labelled as such per protocol). (a) Within-cell temporal sensitivity: for each cell and low-... |
| `p1a_t4_masking.py` | P1-A T4: can non-cloud SW masking (water vapour, surface albedo) explain the low-cloud fixed-tau darkening? Pre-registered (docs/analysis_plan.md P1-A): Kram... |
| `p1a_t5_fingerprints.py` | P1-A T5: spatial fingerprint regression of the low-cloud brightness-term trend (descriptive, not causal). Pre-registered: regress the gridded brightness-term... |
| `p1a_t6_inhomogeneity.py` | P1-A T6 (post-hoc, pre-specified in docs/analysis_plan.md before data were examined): cloud inhomogeneity. Hypothesis: low clouds became more horizontally he... |
| `p1a_t7_calibration_bound.py` | P1-A T7 (post-hoc, added after P1-C): how large an imager-vs-CERES calibration drift would be needed to produce the fixed-tau brightness terms as an artefact... |
| `p1a_t8_timeshape.py` | P1-A T8 (post-hoc, added after P1-D showed standard RT explains only ~5-20% of the fixed-tau dimming): is the brightness term a gradual trend (physical) or a... |
| `p1b_ccf_components.py` | P1-B: CCF attribution of each low-cloud SW component (pre-registered in docs/analysis_plan.md). Targets: low-cloud SW CRE components from stage0c_diag_decomp... |
| `p1c_cover_independent.py` | P1-C robustness (post-hoc, labelled): cover-driven share of the SW CRE trend from an independent cloud product. Cloud fraction: Aqua MODIS C6.1 MYD08_M3 day-... |
| `p1c_sw_budget.py` | P1-C: full SW budget of the 2003-2022 darkening by process (pre-registered in docs/analysis_plan.md). All-sky reflected SW per cell: R_all = (1 - F) R_clr + ... |
| `p1d_rt_sensitivities.py` | P1-D (pre-specified 2026-10-29): radiative-transfer sensitivities of low-cloud reflected SW at FIXED RETRIEVED tau. Run with the RRTMG environment: .tools/rt... |
| `p1e_diag_components.py` | P1-E post-hoc diagnostic (labelled post-hoc, added 2026-10-29 after the Aqua result): split the Q = ln(CERES/MODIS) trends into their CERES and MODIS radianc... |
| `p1e_diag_nb2bb.py` | P1-E post-hoc diagnostic (labelled post-hoc, 2026-10-29): how much of the CERES broadband trend at fixed tau is seen by the MODIS bands? Within geometry x ta... |
| `p1e_overlap.py` | P1-E post-hoc (labelled post-hoc, 2026-10-29, after the NOAA-20 result): the same fixed-tau trends for Aqua, Terra and NOAA-20 over their common months (May ... |
| `p1e_ssf_test.py` | P1-E: decisive test of the fixed-tau dimming with directly measured CERES SSF footprints (pre-registered in docs/analysis_plan.md, 2026-10-29). Classes (sele... |
| `p1f_clear_ocean.py` | P1-F: spectral-shape test of the CERES SW calibration (pre-registered in docs/analysis_plan.md, 2026-10-29 17:55 UTC). Clear ocean (bluest scene) vs low liqu... |
| `p1g_nd_continuity.py` | P1-G: is the Aqua MODIS N_d decline instrumental? (pre-registered in docs/analysis_plan.md, 2026-10-29 18:55 UTC) NASA continuity product CLDPROP_M3 v1.1 (sa... |
| `p1h_spectral_closure.py` | P1-H (pre-registered 2026-10-30, docs/analysis_plan.md): quantitative spectral closure of the calibration-residual hypothesis for the fixed-tau low-cloud dim... |

## `scripts/temperature_records/`: Lower-tropospheric temperature records against radiosondes, GRUAN and radio occultation; the late-2017 step

| Script | What it does |
|---|---|
| `g6_sonde_t700.py` | G6: arbitrate the 700 hPa temperature trends of the G5 EIS sources with IGRA v2.2 radiosonde monthly means. Pre-registered in docs/analysis_plan.md (2026-10-... |
| `g6b_cuon.py` | G6b-CUON: does radiosonde homogenisation change the G6 verdict? (pre-registered in docs/analysis_plan.md, 2026-11-04 08:01 UTC; text sha256 in outputs/logs/p... |
| `g89_gruan.py` | G89 (docs/analysis_plan.md, pre-registered 2026-11-25; sha256 in docs/prereg_hashes.txt): GRUAN reference profiles against the homogenised IGRA reference of ... |
| `g91_stabilisation.py` | G91 (docs/analysis_plan.md, pre-registered 2026-11-25T05:42:01Z; registration committed in ed0c2b0 before this script): lower- tropospheric stabilisation aga... |
| `g93_marine_stability.py` | G93 (docs/analysis_plan.md, pre-registered 2026-11-25T05:56:38Z; registration committed in 5733f5b before this script): marine lower- tropospheric stability ... |
| `g93_marine_stability_posthoc.py` | G93 post-hoc (2026-11-25, after the G93 result; not registered): at the marine stations used by G93 Part 1, the observed (sonde T700 - OISST) trend split int... |
| `g95_sounder_bias.py` | G95 (docs/analysis_plan.md, pre-registered 2026-11-25T05:56:38Z; registration committed in 5733f5b before this script): dated tests of the IR-sounder T700 bi... |
| `g95_sounder_bias_posthoc.py` | G95 post-hoc (2026-11-25, after the G95 result; not registered; review of 2026-11-25): the 2017-11 step against raw and homogenised sondes for every product,... |
| `g96_step_robustness.py` | G96 (docs/analysis_plan.md, pre-registered 2026-11-25T06:29:20Z; registration committed in a6db4a8 before this script): does G88's sign flip, and G13's minor... |
| `g98_sonde_side.py` | G98 (docs/analysis_plan.md, pre-registered 2026-11-27T12:08:10Z; sha256 in docs/prereg_hashes.txt): is the late-2017 product - radiosonde T700 step a change ... |
| `g99_step_fingerprint.py` | G99 (docs/analysis_plan.md, pre-registered 2026-11-27T11:57:00Z; sha256 in docs/prereg_hashes.txt): at which levels, where and in which month is the late-201... |
| `g100_airs_counts.py` | G100 (docs/analysis_plan.md, pre-registered 2026-11-27T11:57:00Z; sha256 in docs/prereg_hashes.txt): is AIRS v7's 700 hPa cold drift against the radiosondes ... |
| `g102_ro_step.py` | G102 (docs/analysis_plan.md, pre-registered 2026-11-28T10:12:40Z; sha256 in docs/prereg_hashes.txt): is the late-2017 free-tropospheric step in the reanalyse... |

## `scripts/cloud_attribution/`: Cloud-controlling-factor attribution of the darkening, model tests and residuals

| Script | What it does |
|---|---|
| `g7_residual_aerosol.py` | G7: is the CCF residual of the low-cloud darkening patterned like the sulphate decline? Pre-registered in docs/analysis_plan.md (2026-10-31 04:10 UTC). Resid... |
| `g7_zonal_target.py` | G7 post-hoc (labelled, 2026-10-31): zonal-mean trends of the G5 target (SWCRE_low', 5-degree boxes) by period, to check whether the SH mid-latitude darkening... |
| `g8_sh_residual.py` | G8: why do local CCFs miss the SH mid-latitude darkening? (pre-registered in docs/analysis_plan.md, 2026-10-31 07:20 UTC) Region: 5-degree target boxes centr... |
| `g9_sh_candidates.py` | G9: candidate causes of the SH mid-latitude CCF residual beyond G8 (pre-registered in docs/analysis_plan.md, 2026-11-04 08:00 UTC; text sha256 in outputs/log... |
| `g10_sh_cloudtypes.py` | G10: which clouds carry the 40-60 S darkening, and does storm-track activity explain it? (pre-registered in docs/analysis_plan.md, 2026-11-05 01:52 UTC; text... |
| `g13_global_allcloud.py` | G13: how much of Earth's all-cloud SW darkening does sonde-checked meteorology explain? (pre-registered in docs/analysis_plan.md, 2026-11-05 20:13 UTC; text ... |
| `g14_robustness.py` | G14: robustness of the G13 headline to the target product (EBAF), the NOAA-20 merge (Terra+Aqua only) and the CCF method's out-of-sample trend skill (pre-reg... |
| `g15_biogenic_smoke.py` | G15: do marine biogenic aerosol (chlorophyll-a proxy) or smoke (OM, BC AOD) explain the unexplained darkening? (pre-registered in docs/analysis_plan.md, 2026... |
| `g17_referee.py` | G17: answers to the referee review of the draft (pre-registered in docs/analysis_plan.md, 2026-11-10 04:41 UTC; sha256 in docs/prereg_hashes.txt). a syntheti... |
| `g18_cv_skill.py` | G18: does the CCF model have interannual skill where its trend fails (40-60 degrees)? (pre-registered in docs/analysis_plan.md, 2026-11-10 04:58 UTC; sha256 ... |
| `g19_clearsky_split.py` | G19: is the mid-latitude all-cloud SW CRE trend a cloud darkening or a clear-sky brightening? (pre-registered in docs/analysis_plan.md, 2026-11-10 05:10 UTC;... |
| `g20_cmip6_bands.py` | G20: is the observed mid-latitude SW cloud darkening inside the CMIP6 forced-plus-internal range? (pre-registered in docs/analysis_plan.md, "G20", 2026-11-10... |
| `g21_structural.py` | G21: does the mid-latitude sign failure depend on the stability term, on land, on season, or on the definition of the cloud signal? (pre-registered in docs/a... |
| `g22_displacement.py` | G22: is the mid-latitude SW darkening a displacement of the storm-zone cloud field or a weakening in place, and can a regime-area decomposition tell the two ... |
| `g23_perfect_model.py` | G23: does the CCF method reconstruct mid-latitude SW cloud trends in models, where the answer is known? (pre-registered in docs/analysis_plan.md, "G23", 2026... |
| `g53_calibrated_sign.py` | G53: does the meteorological residual survive every plausible CERES drift? (pre-registered in docs/analysis_plan.md, 2026-11-17T10:03:06Z). Corrected residua... |
| `g59_zelinka_target.py` | G59 (docs/analysis_plan.md, pre-registered 2026-11-18T11:33:51Z; tracker task B): where do this project and Zelinka et al. (2026, Commun. Earth Environ., doi... |
| `g62_class_feedback.py` | G62 (docs/analysis_plan.md, pre-registered 2026-11-18T12:09:30Z): does the part of the low-cloud SW anomaly that climatological- kernel targets leave out res... |
| `g81_amip_trends.py` | G81 (docs/analysis_plan.md, pre-registered 2026-11-24T12:06:13Z) and G81a (12:13:21Z): 2003-2019 trends of the SW cloud effect in observed-ocean-forced atmos... |
| `g82_feedback_link.py` | G82 (docs/analysis_plan.md, pre-registered 2026-11-24T12:18:48Z; sha256 in docs/prereg_hashes.txt): across CMIP6 models, does G23's 40-60 S residual E_m trac... |
| `g87_nd_regimes.py` | G87 (docs/analysis_plan.md, pre-registered 2026-11-24T15:21:52Z; sha256 in docs/prereg_hashes.txt): marine cloud droplet number (N_d) trends in remote (low, ... |
| `g90_residual_warming.py` | G90 (docs/analysis_plan.md, pre-registered 2026-11-25T05:28:43Z; sha256 in docs/prereg_hashes.txt): is the sonde-consistent CCF residual of the low-cloud tre... |
| `g92_residual_after_drift.py` | G92 (docs/analysis_plan.md, pre-registered 2026-11-25T05:42:01Z; registration committed in ed0c2b0 before this script): the global cloud darkening left after... |
| `g94_energy_budget_fork.py` | G94 (docs/analysis_plan.md, pre-registered 2026-11-25T05:56:38Z; descriptive, no decision; registration committed in 5733f5b before this script): per-kelvin ... |

## `scripts/southern_shift/`: The 2015-16 southern mid-latitude shift: lidar, microwave, imager and model tests

| Script | What it does |
|---|---|
| `g11_misr_cth.py` | G11: does MISR stereo see the 40-60 S low/mid cloud shift of the FBCT (MODIS cloud-top pressure) split? (pre-registered in docs/analysis_plan.md, 2026-11-05 ... |
| `g12_caliop_phase.py` | G12: does an independent lidar phase record (CALIOP) confirm the G9 D2 lead? (pre-registered in docs/analysis_plan.md, 2026-11-05 20:13 UTC; text sha256 in o... |
| `g24_property_budget.py` | G24: did the liquid clouds of the mid-latitude oceans lose droplets or lose water, and does the droplet-number change account for the darkening? (pre-registe... |
| `g25_type_budget.py` | G25: is the 40-60 degree darkening a loss of cloud amount, a shift from thick to thin optical-depth classes, or a dimming within cloud types? (pre-registered... |
| `g26_microwave_lwp.py` | G26: did the cloud liquid water of the mid-latitude oceans fall, measured without a visible channel? (pre-registered in docs/analysis_plan.md, "G26", 2026-11... |
| `g32_step.py` | G32 (pre-registered in docs/analysis_plan.md, 2026-11-12T10:22:19Z): is the southern darkening a step after 2016, and is that step the cloud response to the ... |
| `g33_shift.py` | G33: how unusual is the shift of the mid-latitude SW cloud effect after 2015 against CMIP6 control-run variability and against the forced runs? (pre-register... |
| `g34_ice_and_evenness.py` | G34: does the southern mid-latitude shift follow the Antarctic sea-ice retreat (Part A), and did the liquid clouds become more uneven (Part B)? (pre-register... |
| `g35_independent_step.py` | G35: do two instruments that share nothing with CERES show the southern shift of 2016? (pre-registered in docs/analysis_plan.md, "G35", 2026-11-12T15:42:32Z)... |
| `g36_lidar_step.py` | G36: does the space lidar (CALIOP, no visible-channel calibration) see the southern clouds become thinner or change phase or height at the shift? (pre-regist... |
| `g37_droplets_and_ice.py` | G37: does the loss of cloud droplets at the southern shift follow the Antarctic sea-ice retreat, and does the darkening follow the droplets? (pre-registered ... |
| `g38_ice_pattern_controls.py` | G38: is the link between the southern darkening and the sea-ice retreat carried by the cloud-controlling factors or by a circulation change common to both? (... |
| `g39_lidar_sectors.py` | G39: does the lidar see the sector pattern of the southern shift? (pre-registered in docs/analysis_plan.md, "G39", 2026-11-12T20:25:12Z) Units: 12 thirty-deg... |
| `g40_lidar_closure.py` | G40: how much of the CERES darkening, in its pattern and in its mean, goes with a change of opaque cloud seen by the lidar, in six belts? (pre-registered in ... |
| `g41_three_way_closure.py` | G41: does the loss of cloud droplets account for the part of the CERES darkening that the lidar does not see? (pre-registered in docs/analysis_plan.md, "G41"... |
| `g42_lidar_closure_global.py` | G42: the lidar closure of the CERES darkening over the whole lidar record and every belt from 60 S to 60 N (pre-registered in docs/analysis_plan.md, "G42", 2... |
| `g44_cover_imager_vs_lidar.py` | G44: do the passive imagers and the lidar agree on whether cloud cover fell while CERES albedo fell? Steps 2017-2022 minus 2007-2014 of imager cloud fraction... |
| `g45_joint_budget.py` | G45: does the darkening close? Joint analytic budget of the CERES ocean albedo step (2017-2022 minus 2007-2014) from cloud amount, microwave cloud water, dro... |
| `g46_water_arbitration.py` | G46: which microwave sensor drifts, F17 or AMSR2, and does the water systematic that decided G45 survive? Arbitration with GMI and WindSat; budget re-run wit... |
| `g49_avhrr_cover.py` | G49: does an AVHRR cloud record (CLARA-A3) see the G44 cover changes? Ocean cloud fraction, G42's bands, step 2017-2020 (primary) and 2017-2022 against 2007-... |
| `g52_step_misr.py` | G52: is the 2016 southern shift in an independently calibrated instrument once its drift is fitted over the whole record? (pre-registered in docs/analysis_pl... |
| `g54_paired_step.py` | G54 (pre-registered in docs/analysis_plan.md, 2026-11-17T10:03:06Z): does the 2016 southern step survive in CERES/MISR footprint pairs? Footprints: misr_tc (... |
| `g55_modis_broadband.py` | G55 (docs/analysis_plan.md, pre-registered 2026-11-17): is the 40-60 S darkening in an independently calibrated radiometer (MODIS, narrow-to-broadband) viewi... |
| `g56_step_mechanisms.py` | G56: what changed in the southern clouds at the 2015-16 step? (pre-registered in docs/analysis_plan.md, "G56", 2026-11-17T18:33:03Z) Records (all monthly, ba... |
| `g57_step_ratio.py` | G57 (docs/analysis_plan.md, pre-registered 2026-11-18T11:21:17Z; tracker task A): is the 2015-16 southern step in MODIS radiances viewing the same CERES foot... |
| `g58_liquid_budget.py` | G58 (docs/analysis_plan.md, pre-registered 2026-11-18T11:26:37Z; tracker task C): does a thinning of liquid cloud (less water, larger droplets) account for t... |
| `g60_visible_ratio.py` | G60 (docs/analysis_plan.md, pre-registered 2026-11-18T12:00:55Z): with the visible channels of Loeb et al., CERES STM Oct 2026 (0.469, 0.645, 0.858 um, train... |
| `g61_water_ccf_step.py` | G61 (docs/analysis_plan.md, pre-registered 2026-11-18T12:16:12Z): does meteorology predict the microwave liquid-water fall at the 2015-16 step in the tropics... |
| `g64_energy_share.py` | G64 (docs/analysis_plan.md, pre-registered 2026-11-18T17:58:33Z): how much did the 40-60 S ocean contribute to the measured rise in Earth's absorbed sunlight... |
| `g65_amip_step.py` | G65 (docs/analysis_plan.md, pre-registered 2026-11-18T18:07:44Z): do atmospheres forced by the observed ocean and sea ice reproduce the 2015-16 southern clou... |
| `g66_ensembles.py` | G66 (docs/analysis_plan.md, pre-registered 2026-11-18T19:22:36Z): multi-model observed-ocean-forced ensembles and the 2015-16 southern cloud step; forcing-fi... |
| `g67_omi_step.py` | G67 (docs/analysis_plan.md, pre-registered 2026-11-18T19:29:19Z): does OMI (Aura, collection 4) show the 2015-16 southern darkening? Stages (.venv/bin/python... |
| `g68_posthoc_full_lowcloud.py` | G68 post-hoc (not registered, 2026-11-18): trend and step of R, T and T* (unobscured low cloud) over ice-free 40-60 S ocean; -> outputs/g68/posthoc_full_lowc... |
| `g68_within_type_split.py` | G68 (docs/analysis_plan.md, pre-registered 2026-11-18T20:02:10Z): split of the 40-60 S within-cloud-type low-cloud darkening into cloud reflectance, clear-sk... |
| `g69_selection_null.py` | G69 (docs/analysis_plan.md, pre-registered 2026-11-19T05:02:21Z; sha256 in docs/prereg_hashes.txt): is the 2015-16 southern shift of the SW cloud effect larg... |
| `g70_reference_dating.py` | G70 (docs/analysis_plan.md, pre-registered 2026-11-19T05:02:22Z; sha256 in docs/prereg_hashes.txt): how much of the southern step can a latitude-uniform meas... |
| `g71_geo_free_sectors.py` | G71 (docs/analysis_plan.md, pre-registered 2026-11-19T05:08:11Z; sha256 in docs/prereg_hashes.txt): is the concentration of the southern step at 150 E-150 W ... |
| `g72_amount_vs_incloud.py` | G72 (docs/analysis_plan.md, pre-registered 2026-11-24T03:29:28Z; sha256 in docs/prereg_hashes.txt): split of the 40-60 S SW cloud-effect window change into a... |
| `g77_drizzle_index.py` | G77 (docs/analysis_plan.md, pre-registered 2026-11-24T11:41:25Z; sha256 in docs/prereg_hashes.txt): a southern-specific rise of the drizzle-and-heterogeneity... |
| `g78_rain_efficiency.py` | G78 (docs/analysis_plan.md, pre-registered 2026-11-24T11:41:42Z; sha256 in docs/prereg_hashes.txt): did the ratio of rain rate to cloud liquid water rise ove... |
| `g79_ice_clouds.py` | G79 (docs/analysis_plan.md, pre-registered 2026-11-24T12:05:55Z) and G79a part (a) (12:13:21Z): trends of MODIS Aqua ice-cloud optical depth, effective radiu... |

## `scripts/radiometry/`: CERES calibration and daytime longwave: independent radiometers, invariant targets, ocean heat, EBAF

| Script | What it does |
|---|---|
| `g16_misr_pattern.py` | G16: does MISR (independently calibrated) confirm the spatial pattern of the darkening? (pre-registered in docs/analysis_plan.md, 2026-11-10 04:19 UTC; sha25... |
| `g27_outside_checks.py` | G27: is the mid-latitude darkening seen outside the combined CERES shortwave record, and does it have a longwave counterpart? (pre-registered in docs/analysi... |
| `g28_desert_sites.py` | G28: drift of the MISR albedo product (MIL3MAL) and of CERES EBAF at six pseudo-invariant desert sites (pre-registered in docs/analysis_plan.md, 2026-11-12; ... |
| `g29_misr_bands.py` | G29: does the MISR blue band, whose calibration drift is small, confirm the size of the darkening CERES reports? (pre-registered in docs/analysis_plan.md, "G... |
| `g30_misr_desert_ensemble.py` | G30: MISR's drift from an ensemble of bright, nearly cloud-free desert cells, and the fraction f of the CERES ocean darkening of Jul 2011-Dec 2019 that the M... |
| `g31_dcc_absolute.py` | G31 (pre-registered in docs/analysis_plan.md, 2026-11-12T06:04:41Z): absolute trends of MISR (four bands), CERES and MODIS at deep convective clouds (class 2... |
| `g43_invariant_targets.py` | G43: does CERES darken where nothing should change? Common-mode change of the CERES SW record at invariant targets (East Antarctic plateau in midsummer, dese... |
| `g48_hour_check_diagnostic.py` | G48, POST-HOC diagnostic of the registered hour-check stop (the run stopped at 2021-10). Computes no trend, step or T. 1. Clock check: for every ScaRaB orbit... |
| `g48_scarab_ceres.py` | G48: does CERES drift against an independently calibrated broadband radiometer? CERES SYN1deg-MHour Ed4B against ScaRaB-3 (Megha-Tropiques) L2B, 30 S-30 N, 2... |
| `g48p_screen.py` | G48-P: post-hoc screen of non-physical ScaRaB orbits (docs/analysis_plan.md, "### G48-P", 2026-11-16T12:32:00Z). Imports scripts/radiometry/g48_scarab_ceres.... |
| `g50_coincident.py` | G50: CERES Terra FM1 and Aqua FM3 against ScaRaB-3 in coincident samples (same UTC date, UTC hour and 1-degree cell), ocean 30 S-30 N, 2012-2020. Pre-registe... |
| `g50p_scene.py` | G50-P: scene dependence of the CERES-ScaRaB drift (post-hoc). Registered in docs/analysis_plan.md ("### G50-P: scene dependence of the CERES-ScaRaB drift (po... |
| `g51_radiance_pairs.py` | G51: instrument or flux conversion? CERES against ScaRaB-3 at radiance level, geometry-matched footprint pairs, ocean and land 30 S-30 N, 2012-2020. Pre-regi... |
| `g73_calibration_ceiling.py` | G73 (docs/analysis_plan.md, pre-registered 2026-11-24T03:42:24Z; sha256 in docs/prereg_hashes.txt): can one CERES SW gain change, the same at every latitude,... |
| `g74_matched_sun_angle.py` | G74 (docs/analysis_plan.md, pre-registered 2026-11-24T07:44:26Z; sha256 in docs/prereg_hashes.txt): does the mid-latitude residual (observed minus sonde-cons... |
| `g75_scarab_sun_angle_transfer.py` | G75 (docs/analysis_plan.md, pre-registered 2026-11-24T11:00:53Z; sha256 in docs/prereg_hashes.txt): CERES Terra + Aqua against ScaRaB-3 by sun-angle bin (G50... |
| `g76_misr_high_sza.py` | G76 (docs/analysis_plan.md, pre-registered 2026-11-24T11:24:13Z; sha256 in docs/prereg_hashes.txt): does CERES Terra darken against MISR faster at sun angles... |
| `g85_ohc_drift_bound.py` | G85 (docs/analysis_plan.md, pre-registered 2026-11-24T12:35:39Z; sha256 in docs/prereg_hashes.txt): the uniform CERES SW gain drift that ocean heat uptake al... |
| `g86_bsrn_conservation.py` | G86 (docs/analysis_plan.md, pre-registered 2026-11-24T13:58:32Z; sha256 in docs/prereg_hashes.txt): BSRN ground pyranometers against CERES EBAF top-of-atmosp... |
| `g97_myhre_stress.py` | G97 (docs/analysis_plan.md, pre-registered 2026-11-27T11:57:00Z; sha256 in docs/prereg_hashes.txt): how large a CERES shortwave calibration drift would remov... |
| `g101_lw_leak.py` | G101 (docs/analysis_plan.md, pre-registered 2026-11-27T12:31:57Z; sha256 in docs/prereg_hashes.txt): is the CERES longwave trend that carries the observation... |
| `g101b_lw_leak_aqua.py` | G101b (docs/analysis_plan.md, pre-registered 2026-11-27T16:15:37Z, v1 corrected the same day before analysis; sha256 in docs/prereg_hashes.txt): is the CERES... |
| `g101c_lw_wn.py` | G101c (docs/analysis_plan.md, pre-registered 2026-11-27T17:30:19Z; sha256 in docs/prereg_hashes.txt): is G101b's CERES-AIRS day-night LW discrepancy in CERES... |
| `g101d_ebaf_transfer.py` | G101d (docs/analysis_plan.md, pre-registered 2026-11-27T18:54:26Z; sha256 in docs/prereg_hashes.txt): does G101c's daytime-LW artefact appear in Terra, and d... |
| `g103_config_lock.py` | G103 (docs/analysis_plan.md, pre-registered 2026-11-28T10:13:15Z; sha256 in docs/prereg_hashes.txt): are the CERES daytime-LW artefact and Terra's tropical r... |
| `g104_ebaf_offset.py` | G104 (docs/analysis_plan.md, pre-registered 2026-11-28T10:13:29Z; sha256 in docs/prereg_hashes.txt): is the common offset between EBAF and the SW-free CERES ... |
| `g105_land_airs.py` | G105 (docs/analysis_plan.md, pre-registered 2026-12-01T13:28:38Z; sha256 in docs/prereg_hashes.txt): over extratropical land, is the CERES Aqua daytime-longw... |

## `scripts/statistics/`: Calibration of the trend intervals

| Script | What it does |
|---|---|
| `g47_interval_audit.py` | G47: are the trend intervals of the paper calibrated? Coverage audit of darkening.stats.linear_trend and three alternatives. Pre-registered in docs/analysis_... |

## `scripts/figures/`: Figures, drawn from the committed result files only

| Script | What it does |
|---|---|
| `fig_budget.py` | Figure: process budget of the 2003-2022 absorbed-shortwave trend (P1-C), with the fixed-tau terms that the footprint tests show are not separable from CERES-... |
| `fig_footprint_tests.py` | Figure: CERES footprint tests of the fixed-tau low-cloud dimming, and the MODIS N_d cross-check. Panels (95 % CIs from the saved results; nothing is recomput... |
| `fig_paper.py` | Main-text figures for the manuscript (G6b, G13, G14, G16, G8/G9/G15), built from committed outputs only. Fig 1 stability arbitration: (a) product minus homog... |
| `fig_spectral_closure.py` | Figure: can a CERES spectral-calibration residual produce the fixed-tau low-cloud dimming? (P1-H) Panels (95 % CIs from the saved results; nothing is recompu... |

## Not in this repository

- `paper_numbers.py`: manuscript tooling.
- `g63_pi_series_step.py`: reads a data series provided by the CERES science team on request (not redistributed).
- `fetch_igra2.py`, named in the G6 registration, was never a separate script: IGRA v2.2 was fetched by
  `scripts/acquisition/fetch_public_series.py igra2`. The SSF1deg extracts (G27) are fetched by
  `scripts/acquisition/fetch_extract.py SSF1DEG_TERRA|SSF1DEG_AQUA`, not the `fetch_ssf1deg.py` the plan mentions as an option.
