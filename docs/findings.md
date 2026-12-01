# Current findings (updated 2026-11-28; sections to G51, southern state summary to G87, global result to G96, radiometry and step tests to G104; external-audit response 2026-11-28)

One page per claim. Status words: **robust** (holds under every specification tested), **supported** (holds in
the pre-registered specification, with caveats), **open**, **withdrawn**. Details, numbers and the order in which
things were decided are in `docs/analysis_plan.md` (pre-registrations are dated there). Figures:
`outputs/figures/fig_budget.*`, `fig_footprint_tests.*`, `fig_spectral_closure.*`, `fig1_stability.*`, `fig2_where.*`,
`fig3_robust.*`, `fig4_residual.*`.

## Radiometry and the late-2017 step on 2026-11-28 (G97-G104; every item pre-registered and reviewed unless labelled; manuscript v1.0)

- **The shortwave half of the low-ECS exclusion is within calibration uncertainty (G97, supported).** Replicating Myhre et al.
  (2025): CERES 2001-2023 ASR +0.816 [0.615, 1.017], −OLR −0.301 [−0.459, −0.144] W m⁻² dec⁻¹ (90 %); band threshold 2.97 K
  (published 2.93). A uniform SW gain drift of 0.097 % dec⁻¹ (≈0.095 W m⁻² dec⁻¹) moves the exclusion to 2.5 K; 0.21 brings the
  largest low-ECS member to CERES. Ocean heat uptake allows 0.44 (G85). The LW exclusion holds as measured (0 of 10 ECS < 2.5 K
  members inside; a +0.040 shift would admit the closest).
- **CERES daytime LW carries an artefact outside the tropics, in both instruments (G101c, G101e, supported).** Against each
  instrument's own window channel: Aqua extratropical ocean +0.301 [0.223, 0.379] (2003-2021), tropical +0.008 (the Ed4 tuning
  domain); every day: Aqua +0.418 (2003-2014), Terra +0.160 [0.095, 0.225] (2003-2019); Terra tropical −0.189 (2003-2014, cause
  unknown; opposite sign, inside the tuning domain). Not dependent on the slope choice.
- **Transfer to EBAF: pattern consistent (post hoc), absolute size not established (G101e).** Extratropical W2 D +0.100 [0.053, 0.147] against P 0.123
  ("not resolved"); W1 "reported, not decided" (tropical falsifier). Post hoc: the extratropical-minus-tropical contrast of D matches
  the prediction; +0.192 [0.124, 0.260] against +0.148 predicted (2003-2019); EBAF's excess falls short of the prediction in every region (by 0.02-0.07, 2003-2019; 0.07-0.25, 2003-2014) because of the cell-sampling mismatch identified in the third audit (registered construction). Over 60° S-60° N the registered D = +0.028 [−0.051, +0.106]; on matched cells D = +0.095 [+0.050, +0.141] (post hoc, third audit),
  above the 0.040 that matters. G101 (SYN fields) is invalid; G101b (against AIRS)
  left attribution open.
- **The late-2017 step (G98, G99, G100).** MERRA-2 − ERA5 steps +0.174 K at 700 hPa and +0.235 at 200 hPa with no sondes involved;
  850 hPa near zero by cancellation of bands. Every reanalysis steps warm against raw sondes at 850-500 hPa. No sonde-side
  signature (day − night +0.005 registered, −0.003 K on a post-hoc common mask, MDE 0.033; cold − warm +0.006; hardware change +0.008, post hoc). US stations step more (+0.156,
  open). All three registered fingerprints are labelled inconsistent; on review the RO and radiance hypotheses fail on narrow margins and are not discriminated, the sonde hypothesis fails under every reading: cause unresolved. The AIRS drift is not retrieval yield (4.5 %).
- **The late-2017 step is in MERRA-2 (G102, supported; review-corrected reading).** Against GNSS radio occultation at 200 hPa MERRA-2
  steps +0.204 K (p < 0.001, every 30° band), ERA5 −0.026, JRA-3Q −0.043; raw sondes agree (MERRA-2 +0.170, ERA5 −0.045, JRA-3Q −0.035),
  which excludes an occultation-record step. No loss of occultation density at the step (Q 0.91). What changed in MERRA-2: unknown.
- **CERES production configurations (G103).** Registered: not configuration-locked (power only 0.11). Terra's tropical residual fits
  the configuration dates better than 1999 of 2000 random sets: consistent with, not shown to be, locked (exploratory).
- **Land against AIRS (G105, registered 2026-12-01; reviewed).** CERES Aqua against AIRS on Aqua, matched cell-days 2003-2019:
  over extratropical ocean (control) AIRS reproduces the CERES artefact (X +0.405 vs A +0.360); over extratropical land X +0.168
  [−0.102, +0.438] against A +0.610: decision "real day-night change (not a CERES artefact)" (robust to boundaries 25°/35°, masks,
  NH only, windows; undetermined at 40°). G105 cannot separate a real window-broadband change from a daytime window-channel drift
  over land. Current state of the longwave claim: the demonstrated EBAF bias is the ocean's (+0.044 [0.014, 0.074], at the 0.040
  margin; extratropical ocean +0.114); over land a broadband bias is neither shown nor excluded (up to ~+0.44); the 60° S-60° N
  excess (+0.089) and its 2001-2023 projections (+0.080 to +0.089; block 95 % intervals 0.034-0.139, post hoc) are an upper case.
  The longwave half of the exclusion stays unverified, now because the ocean bias sits at the margin and land is unconstrained.
- **EBAF offset (G104).** Inherited from SYN1deg (EBAF − SYN1deg 24-h LW trend < 0.015 in every region); it lies between SYN1deg's
  24-hour mean and the two-overpass estimate; EBAF's adjustment is not the source.
- **External-audit response (2026-11-28, post hoc).** Temporal (block-bootstrap) intervals leave every radiosonde rejection
  standing (ERA5 2003-2017 −0.033 [−0.054, −0.012]). ERA5-only attribution: z 5.13, shares 34 %/13 %, step-removed share 45 %, and the
  40-60° bands still brighten. Over 60° S-60° N the daytime-LW artefact predicts P = +0.085 [+0.048, +0.121] (conservative) in EBAF,
  twice the 0.040 margin (60° S-60° N; superseded by G105: the land part is not a demonstrated bias); EBAF's D = +0.028 only because O = −0.057 cancels it; the Aqua − Terra night-LW trend (+0.011 [−0.092,
  +0.114]) makes the shortwave-free estimate as uncertain as O, so which side carries O is open. Land slope check passes (15 %
  < 30 %). G50 withdrawn in the manuscript for Terra + Aqua (G50-P). Stage 0c: area-mean insolation gives 0.240 (half the gap).
    Not found: any public MERRA-2 or NWS network change in late 2017.
- **Sixth audit (2026-11-29, post hoc): raw sondes against occultation aloft.** Raw sonde − GNSS-RO (460 stations, no reanalysis):
  trends from 2007 (RO covers 5-7 % of station-months before 2006): 200 hPa −0.135 ± 0.036 K dec⁻¹, 300 hPa −0.065 ± 0.029; step at
  2017-11: 200 hPa −0.045 (p 0.28), 300 hPa −0.095 (p 0.014). The
    200 hPa MERRA-2 step placement stands. Seventh audit (post hoc, `outputs/g102/posthoc_hypsometric.json`): the trends are the
  fixed-height/pressure-level mismatch: expected from the rise of the pressure levels alone, 300 hPa −0.087 ± 0.025 or −0.117 ± 0.029
  (ERA5 interpolation or RO lapse rate), 200 hPa −0.144 ± 0.049 or −0.104 ± 0.037 K dec⁻¹; no expected step (−0.013, −0.002 K). So the
  raw sondes show no drift against RO once heights are matched (the earlier "not stable aloft" reading is withdrawn). Implications: the NOAA-20 sentence no longer
  asserts that operational products avoid the subtraction (not documented in the cited source; channel is 5-50 µm).
- **Fifth audit (2026-11-29, post hoc): window channel and land.** Night residual LW_night − b WN_night: Aqua flat (+0.04 [−0.31,
  +0.40], 60° S-60° N), Terra falling (−0.24 [−0.36, −0.12]); with leverage ΔWN/WN_night ≈ 0.2 over land, a window-channel drift can
  change land L by −0.09 to +0.07 (Aqua) and −0.03 to −0.09 (Terra, wrong sign): it does not create the land artefact. Extratropical land L
  Aqua +0.51, Terra +0.50; tropical land +0.24, +0.53. Timing argument weaker over land (morning vs afternoon views). Aqua steps +0.16
  (OLS t 2.8, autocorrelation ignored) in R at April 2005 (cross-track switch); D step +0.018 (t 0.7). Aqua alone to 2021: D +0.094. Projected onto 2001-2023:
  +0.080 to +0.089 (60° S-60° N), +0.069 to +0.077 global if poles unbiased (point estimates; extensions anchored on the fitted line,
  `posthoc_projection.json`; a first version anchored on annual means gave +0.052 to +0.061 and is superseded).
- **Fourth audit (2026-11-29, post hoc): composition-free confirmation.** On a fixed set of cells (cell-month means; every cell
  60° S-60° N qualifies every month), EBAF tracks CERES's own two-overpass average (O +0.006) and exceeds the shortwave-free estimate by
  +0.089 [+0.051, +0.127] over 60° S-60° N, 2003-2019 (24-month block bootstrap [+0.038, +0.139]; P +0.082): about twice the 0.040
  margin, with the autocorrelation-robust lower bound near the margin (superseded by G105: two-thirds of it is land, not a demonstrated bias); +0.066 from 2006. Extratropical ocean +0.114 (block [+0.077,
  +0.151]); land +0.219; ocean +0.044 (block [−0.003, +0.090]). Fixed-cell L agrees within 0.01 with the daily-sample L (Aqua 0.187 vs 0.196, Terra 0.142 vs 0.143). Over land the instruments
  depart at different times (Aqua +0.74 in 2003-2014, Terra +2.6 in 2015-2019).
- **Third audit (2026-11-29, post hoc): EBAF carries the daytime-LW artefact.** The registered offset O was a cell-sampling mismatch
  (EBAF over the fixed region, CERES over the cells valid each day). With EBAF on the same daily cells, O ≈ 0 (+0.011) and D tracks P
  in every region and window: 60° S-60° N +0.095 [+0.050, +0.141] against +0.085 (2003-2019), extratropical ocean +0.118 against
  +0.123, land +0.215 against +0.220; the registered rule would read "transfers" in both windows. Diurnal sampling within SYN1deg
  alone is −0.020, which the matched-cell O (+0.011) does not show (0.03 unexplained). Land day-time slopes are ≈ 15 % below night-time in both instruments (land P +0.197 with them). The P/O readings
  in the bullets below are superseded; the headline figure is the fixed-cell one above.
- **Second audit (2026-11-29, post hoc).** O = D − P is EBAF minus CERES's own two-overpass LW average (window term cancels; identity
  to 10⁻⁴); −0.068 over ocean, land and (fixed area weights) 60° S-60° N; −0.023 over extratropical ocean; −0.057 with the registered sampling. A shortwave-channel-only drift (TOT − SW
  coupling +1) of 0.10 % dec⁻¹ removes both halves of the low-ECS exclusion (3 of 10 members inside the LW interval), invisible to
  ocean heat. IITM-ESM (2.37 K) is missing from the archived trends. G92's largest-member columns: low-cloud residual 0.015, all-cloud
  −0.020, so a positive unexplained darkening is not established under the largest drift.
- **Corrections.** The AIRS V7 infrared-only first guess uses AMSU-A1 microwave channels (earlier drafts said no microwave data).
  The "better than 0.2 % per decade" CERES stability figure is not verified in its cited source and is no longer used. The
  registrations' 0.041 threshold is 0.040 exactly.

## Global result on 2026-11-25 (G88-G96; every item pre-registered and reviewed; numbers in analysis_plan under the G number)

- **Stability records against radiosondes (G6, G6b, G91, G95, G96).** Network-mean product − homogenised sonde T700, K dec⁻¹
  (Jul 2003-Oct 2017 slope; step at 2017-11, AR(1) surrogates). Estimator: slope of the network-mean series; the registered G6/G6b
  values elsewhere (e.g. ERA5 −0.003, AIRS −0.148, CLIMCAPS −0.061, JRA-3Q −0.033) are box means of station slopes, so they differ slightly.
  Temporal intervals (post hoc 2026-11-28, `outputs/g96/posthoc_temporal_ci.json`, 24-month block bootstrap): ERA5 2003-2017
  −0.033 [−0.054, −0.012]; CLIMCAPS full −0.058 [−0.079, −0.037] (raw −0.036 [−0.062, −0.009]); AIRS full −0.144 [−0.178, −0.108];
  JRA-3Q full −0.032 [−0.064, −0.002]; every rejection holds:

  | Product | Full record | 2003-2017 slope | Step |
  |---|---|---|---|
  | ERA5 | −0.002 | −0.033 | +0.046 |
  | MERRA-2 | −0.009 | −0.144 | +0.170 |
  | JRA-3Q | −0.032 | −0.096 | +0.070 |
  | AIRS | −0.144 | −0.144 | +0.007 (n.s.) |
  | CLIMCAPS | −0.058 | −0.097 | +0.054 |

  - **AIRS: rejected.** The sounders are rejected by raw sondes too (no reanalysis involved). AIRS's bias is a steady cold drift,
    largest in the moist tropics (−0.20), with no step at the AMSU-A2 failure.
  - **MERRA-2: excluded.** Its full-record agreement combines a pre-2017 cold drift, a late-2017 warm step and a warm post-step slope.
    MERRA-2 − ERA5 over open ocean shows the same drift and step.
  - **ERA5: the reference.** It is the only record within about 0.04 K dec⁻¹ of the sondes in both windows.
  - **Sonde side (G98, 2026-11-27):** no sonde-side signature in three registered arms; CUON assigns about 0.027 K of ERA5's step to
    the sondes, and US stations step more (open). See the 2026-11-28 section above.
  - GRUAN could not test the reference network (G89 void).
- **The low-cloud natural-variability term changes sign with the stability record (G88, G96).** In Ceppi et al.'s (2026)
  decomposition the unforced term is +0.145 with the sounders and −0.084 with ERA5 + MERRA-2. With ERA5 alone it is:
  - −0.079 [−0.088, −0.069] over 2003-2024;
  - −0.096 over 2003-2017;
  - −0.035 with ERA5's step removed (a bound).
  - The ERA5 + MERRA-2 group loses the flip ("weak") when the step is removed or the record is cut to 2003-2017.
  - With ERA5 alone (the manuscript's numbers): feedback + aerosol + the 0.05 GHG adjustment = 0.69 of the target, and 0.159
    W m⁻² dec⁻¹ (62 %) is unexplained (0.209, 81 %, without the adjustment). The values below are for ERA5 + MERRA-2 (G88).
  - The forced terms account for about 0.72 of the target, as Ceppi et al. find. With radiosonde-consistent stability,
    **0.157 W m⁻² dec⁻¹ (61 %) of the 2003-2024 low-cloud darkening is unexplained** (G88; G92 after the 0.05 GHG adjustment).
  - The unexplained part is not patterned like the zonally asymmetric part of local warming (G90). 62 % of it lies at |lat| ≥ 35°.
  - The observed inversion strengthening is as consistent with a forced response the models miss as with variability: the label
    "natural variability" is qualified.
- **All cloud (G13, G92, G96).** Sonde-checked meteorology explains 0.274 [0.079, 0.408] of the 60° S-60° N all-cloud SW darkening
  (+0.541 W m⁻² dec⁻¹) with ERA5 alone (the same with MERRA-2).
  - Step-removed bound: 0.38 [0.19, 0.51] ("mixed").
  - 2003-2017 (window trend +0.316 ± 0.223): ERA5 predicts brightening (fraction explained −0.205, i.e. a reconstructed trend of
    about −0.065 W m⁻² dec⁻¹).
  - After the largest uniform CERES drift that ocean heat uptake allows, the unexplained global darkening is 0.210 W m⁻² dec⁻¹ (IAP
    bound) or 0.067 (largest variant); with the largest variant and the member reconstructing most it is −0.020, and the low-cloud
    residual 0.015 (G92 registered columns). This is above zero only as a point comparison: the observed trend carries ±0.17.
- **Not supported.**
  - Stabilisation beyond the models without reanalyses (G91, G93): at island and coastal stations sonde T700 − OISST rises
    +0.084/+0.088 K dec⁻¹, inside the CMIP6 range (−0.136 to +0.104). The excess over the model mean is 700 hPa warming; SST warmed
    as in the models.
  - An SST-lag (pattern-effect) explanation of the reanalysis EIS excess (G93; it is T700-driven).
  - Any mechanism or sensitivity number (G94 per-kelvin values are trend ratios, descriptive).
- **Calibration caveats on the residual (referee audit, 2026-11-25).**
  - A uniform CERES drift of the size ocean heat uptake allows would cut the unexplained low-cloud share to 33 % (primary) or 12 %
    (largest variant).
  - Two registered checks are consistent with a drift of about that size: G43 deserts (−0.67 ± 0.29 % dec⁻¹, "CERES darkens at
    the target") and G50 ScaRaB (−0.63 [−1.21, −0.06]).
  - ERA5 itself steps by +0.046 K in late 2017 and is not window-consistent (−0.037).
  - Our target (0.258) exceeds the published 0.22; against 0.22 the unexplained share is 55 %.
- **Depends on.** ERA5 and the radiosondes, partly linked through assimilation. The sondes' own homogeneity is not tested.

## Southern state on 2026-11-24 (every number is in the section named or in analysis_plan under the G number)

- **Question, detection first.** Is the 40–60° S per-cloud dimming larger than the plausible CERES ocean drift at
  southern sun angles? Undecided.
- **Observed.** Southern all-cloud SW cloud effect +0.71 ± 0.36 W m⁻² dec⁻¹, a shift from 2015–16 (§13, §16); ocean albedo
  about −3.0 × 10⁻³, 2017–22 against 2007–14 (§21); Terra and Aqua show it alike (§15).
- **Robust.** Sonde-checked controlling factors predict brightening (no member above +0.03 against +0.72 observed; §8, §11),
  with CERES as target; no cover loss (§20); no lidar loss of opacity, height or phase (§17, §18); no microwave sensor shows a liquid-water fall, a fall is not excluded (§14).
- **Calibration.** ScaRaB, 30° S–30° N: the registered −0.63 fails the sun-angle correction (Terra + Aqua −0.39 [−0.83, +0.04];
  Aqua −0.75 [−1.11, −0.39]; sun angle ≥ 40° +0.15 [−0.39, +0.69]; §22). Transferring it to 40–60° S cannot decide: 31 % of
  southern reflected flux is at sun angles ≥ 60°, where the tropics give almost no matches; expected half-width ≥ 1.5 × 10⁻³
  albedo against −3.0 (analysis_plan "Test S1 power check"; not run). The 2016 shift is the same
  size in raw MISR (−1.01 against CERES −1.02 %), but MISR's own drift and noise leave the fraction ±0.83 (G52 power check;
  not run). No existing record decides the detection question.
- **CERES PI reply (2026-11-17, unpublished, personal communication; analysis_plan "External review").** An independent
  MODIS-based broadband SW record agrees with CERES trends to 0.1 W m⁻² dec⁻¹ (Terra + Aqua, 2002–2022, global), about a
  seventh of the 40–60° S signal; the CERES/ScaRaB ratio trends (§22) are too large to be calibration and reflect
  within-hour diurnal and viewing-geometry sampling. If the bound holds regionally, the southern darkening is real.
- **Regional MODIS check (CERES PI, 2026-11-18; citable as Loeb, CERES STM Oct 2026).** Ocean reflected-SW trends 2002–2022,
  CERES against MODIS narrow-to-broadband: 40–60° N −1.19 ± 0.41 vs −1.06 ± 0.40 (the north is confirmed by an
  independently calibrated radiometer); 60–40° S −0.42 ± 0.32 vs −0.19 ± 0.40 (consistent, but MODIS alone does not
  exclude zero).
- **Same-footprint CERES/MODIS test (G55).** As registered it failed its own falsifier (early scan modes and a Terra 2015
  MODIS-side step dominate), so it gives no verdict on the step. Post-hoc, 2007–2019: the CERES/MODIS ratio drifts by
  −0.82 ± 0.66, −0.58 ± 0.72 and −0.66 ± 0.54 % dec⁻¹ at 40–60° S, 20° S–20° N and 40–60° N (a reviewer diagnostic with no committed
  output; the tropical interval includes zero): similar in every band, so no southern-specific radiometric drift. G56: at the 2016 step the visible cloud structure and the LW cloud effect do
  not change by the needed amount; microwave liquid water falls 1.5–2 % (near the needed size).
- **Same-footprint step test (G57).** Registered outcome: no decision. On the sampled footprints the CERES step itself is not
  detected (Aqua -0.72 ± 1.00 %, Terra -0.91 ± 1.09 %), and Terra and Aqua disagree on the south-minus-tropics ratio step. The
  ratio is precise: in Aqua it fell at every latitude (-0.4 to -0.6 %; north and tropics differ, D_NT +0.26 ± 0.14), with no southern excess
  (+0.15 ± 0.15), so a southern-specific Aqua CERES darkening artefact is bounded at about 0.04 %. The latitude-uniform part is
  not attributed to either instrument.
- **Liquid budget at the step (G58).** At 40-60° S, microwave water (-1.5 %) and larger cloud-top droplets (+0.95 %, VIIRS 2.1 µm)
  predict -0.68 to -1.32 % reflected SW against the CERES -0.95 ± 0.43 %: "liquid thinning accounts for the step". The tropics
  get the same label by a knife edge, so it is not shown to be southern-specific; the north is not supported. The droplet half
  rests on the 2.1 µm radius (with 3.7 µm it nearly vanishes).
- **Visible-channel step test (G60).** With the three visible MODIS channels of Loeb et al., CERES Science Team Meeting, Oct 2026, https://ceres.larc.nasa.gov/documents/STM/2026-10/28_LOEB_FBCT_Results.pdf on the same footprints and the
  full-sampling CERES step (-1.06 ± 0.43 % at 40-60° S), Aqua MODIS reproduces 0.44 of the step (95 % 0.03-0.65): registered
  "undetermined". The rest is an Aqua CERES/MODIS ratio change of -0.5 to -0.7 % at every latitude, not caused by the
  near-infrared channels and too large for the water-vapour term of Loeb et al., CERES Science Team Meeting, Oct 2026, https://ceres.larc.nasa.gov/documents/STM/2026-10/28_LOEB_FBCT_Results.pdf; which instrument carries it is not determined.
- **Is the water fall predicted by meteorology? (G61)** Not run: the AMSR2 record starts 3.5 years before the step and the power
  gate fails in every band.
- **Does the part climatological kernels omit change the low-cloud feedback? (G62)** With Zelinka et al.'s method and 15 CMIP6
  models, the omitted per-class term adds +0.128 ± 0.039 W m⁻² K⁻¹ (60° S-60° N) to a target-based feedback of +0.068 (registered
  "adds"). After removing sea-ice boxes (+0.090 left) and the absorption by extra water vapour above cloud (0.05-0.09), the cloud part
  is 0.00-0.04: a missed cloud feedback is not demonstrated.
- [withheld in the public copy: a data series provided by the CERES science team on request, not redistributed]
- **Contribution to Earth's energy uptake (G64, measured).** Between 2001-14 and 2015-23 the 40-60° S ocean added +0.087 ± 0.048
  W m⁻² to the global-mean rise in absorbed sunlight (+1.10 ± 0.25; share 8 %, 3.5-12 %), +0.10 ± 0.06 to its cloud part (17 %) and
  +0.05 ± 0.06 to net uptake (8 %); a CERES drift of the size of the bound of Loeb et al., CERES Science Team Meeting, Oct 2026, https://ceres.larc.nasa.gov/documents/STM/2026-10/28_LOEB_FBCT_Results.pdf adds ± 0.05 separately. Registered reading
  "uncertain" (the share straddles 10 %). The 40-60° N ocean adds the same absorbed-sunlight amount.
- **Do observed-ocean-forced atmospheres reproduce the southern step? (G65)** Undetermined, and model-dependent: with observed SST and
  sea ice prescribed, three EC-Earth3-family runs show no 2015-16 step at 40-60° S (-0.12 to -0.34 W m⁻² against +1.08 ± 0.68 observed),
  NorESM2-LM shows one (+1.60 ± 1.16). Larger AMIP sets (CERESMIP) are not yet public.
- **Multi-model observed-ocean ensembles (G66).** Four model families, each with time-varying and fixed external forcing (CESM2 20+20,
  NorESM2 6+6, HadGEM3 3+3, GFDL AM4 20+20 members): by the registered rule they "generally do not" reproduce the southern step (only
  CESM2's varying arm does, +0.69 ± 0.31, and with a -0.26 pp cover loss the observations do not show); no family is ocean-driven
  (varying and fixed both stepping). CESM2 GOGA vs TOGA: GOGA +0.35 ± 0.45, TOGA -0.12 ± 0.29, difference +0.47 ± 0.50, "undetermined".
  The model evidence cannot tell a missing model process from a partial measurement artefact.
- **Is the 2015-16 southern change an abrupt event? (G69)** Not demonstrated. With break month and latitude belt chosen
  and a linear trend allowed, the 40-60° S SW cloud effect (EBAF, 2001-2025) is not distinguishable from trend plus red noise
  (p_A 0.52, p_B 0.998, CMIP6 control windows p_C 0.999); its best break is 2009-09, below the trend (2015-08 if the record ends
  2022-12). The test has under half the power to tell a +1.08 shift from the trend, so "abrupt event" and "regime shift" must not
  be claimed; Jones & Ricketts (2025) date a 30-60° S OSR shift to 2017 without this correction. The largest breaks in any belt
  are at 20-50° N in 2020-08 (descriptive; "marginal" by G69's rule, control-window p_C 0.013-0.021).
- **A uniform CERES calibration change: bounded, not excluded (G73, G73b, G84, G85).** G85 (ocean heat uptake, registered "it could carry part of it"): a uniform drift up to 0.65 % dec⁻¹ (ocean-only, IAP 2005-2022; 0.44 globally) is allowed, which could produce up to 0.45 W m⁻² dec⁻¹ at 40-60° S, 71 % of the observed +0.63 (45-127 % across products and windows; rerun 2026-11-24 with complete windows; about one-fifth to one-third at central values). The calibration route for the southern darkening is therefore open at the uniform-drift level, closed at high SZA (G76b). Paired with IAP (G85b, verification failed, descriptive): CERES's excess +0.14 [-0.01, +0.28] W m⁻² dec⁻¹ (2005-2022), which would allow a uniform drift carrying up to 45 % of the observed southern darkening; NCEI pairs put the excess above zero (+0.31 [+0.04, +0.57]). G84 (registered "not robust"): G73b's tight bound comes from opposite residuals in the two tropical halves cancelling; each half alone allows a uniform drift of 1.3-1.4 % dec⁻¹, enough to carry the mid-latitude residuals. The independent bound is ScaRaB over tropical ocean (G50-P, post-hoc): -0.39 [-0.83, +0.04] % dec⁻¹, i.e. at most about half of the southern residual. The original G73/G73b text follows: A gain change scales clear and
  cloudy reflected SW alike, so it moves the cloud effect by g·C̄ in every band. Sonde-checked meteorology closes the tropical
  trend (residual +0.006 ± 0.19 W m⁻² dec⁻¹), which limits such a gain drift to 0.46 % dec⁻¹; producing the 40-60° residuals
  (+1.08 S, +0.95 N) would need at least 0.94 and 1.02 % dec⁻¹. The tropics-allowed drift produces 29 % (S) and 24 % (N) of the
  central residuals (49 % and 45 % of their lower 95 % ends). An injected uniform gain drift appears in the residual at 100 % of its
  size in all three bands (review). Registered outcome: "cannot carry". Not covered: a calibration error that depends on scene
  type, sun angle or latitude, or a tropical cloud trend that cancels a gain drift. **Sun angle (G74):** in the months when the
  mid-latitudes are seen at tropical overpass sun angles (S Oct-Feb, N Apr-Aug) the residual stays +0.95 ± 0.48 (S) and
  +1.16 ± 0.53 (N), while the tropics in the same months stay closed (+0.03, +0.09). Registered outcome "cannot carry"; on
  review the **north is robust** to stricter matching (needed drift ≥ 1.42 % dec⁻¹ against 0.46 allowed) but the **south is not**
  (months with every row at tropical angles, or orbit-corrected overpass times: lower ends 0.23-0.32, "undetermined"). Still
  open: a sun-angle error at large angles for the south, and scene-type or viewing-geometry dependent errors. G74 used G73b's
  full-tropics ceiling; against either tropical half alone (1.28-1.39 % dec⁻¹, G84) the north's matched-month lower end (1.28) is
  borderline and the south's (0.69) is below it.
  **ScaRaB by sun angle (G75):** registered outcome "primary void": the θ 60-80° bins (31 % of the southern reflected sunlight)
  have matches but too few valid months per year for a trend. Descriptive: at θ < 60° (69 %) the independent radiometer shows no
  CERES darkening drift (mean over the covered share +0.33 ± 0.72 % dec⁻¹); an error confined to θ 60-80° would have to reach
  ≥ 2.2 % dec⁻¹ to carry the southern residual. **MISR at high solar zenith angle / low sun (G76, G76b):** the footprint version failed its power gate;
  the monthly all-day version (CERES SSF1deg-Terra against MISR MIL3MAL broadband albedo) passed it and gives a high-SZA (low-sun) minus
  low-SZA trend difference of -0.17 ± 0.50 % dec⁻¹ at 40-60° S (registered, wording "high-sun" = high SZA: "a high-SZA CERES error large enough to carry the
  southern residual is excluded"; a -2.2 % dec⁻¹ high-SZA drift would show as about -1.8 after the month classes' mixing; bound on a
  drift at θ ≥ 60° about -0.8 % dec⁻¹; robust to every variant the review tried). Calibration for the south: a high-SZA (low-sun) error (G76b) is
  excluded; a uniform gain change is bounded to at most about half of the residual (ScaRaB; G73b's tighter bound is not robust, G84); below 60° the support is descriptive (G75, ScaRaB). Not covered: an error common
  to CERES and MISR at high SZA (MISR's clear-sky albedo uses CERES ADMs), a scene-dependent error, or a winter-only scene trend.
- **Atmosphere models given the observed ocean (G81, G81a; 2026-11-24; reviewed).** At 40-60° S, none of four families' 2003-2019 runs
  with observed SST and sea ice darkens the clouds (AM4 −0.23 ± 0.10, CESM2 +0.09, HadGEM3 +0.03, NorESM2 −0.33). The observed
  2003-2019 southern trend is itself uncertain (+0.57 ± 0.61), so the gap is significant for AM4 and NorESM2 only. CESM2 raises southern
  liquid water about 1 % dec⁻¹. Tropical rows match. Global and northern rows cannot discriminate: the observed 2003-2019 global trend
  includes zero, and fixed-forcing runs "reproduce" it too. G81 says nothing about the cause of the coupled shortfall (G20).
- **Marine droplet-number decline by sulfate regime (G87; 2026-11-24; reviewed).** Registered outcome "mixed".
  - Aqua 3.7 µm, 2003-07..2022-06: outflow ocean (CAMS sulfate −16 % dec⁻¹) −8.1 ± 1.2 % dec⁻¹; remote ocean (sulfate not falling)
    −2.4 ± 1.5; paired difference −5.7 ± 2.0. Outflow carries 60 % of the ocean-mean decline on a third of the area; sulfate-patterned
    excess about half of the decline.
  - The remote decline comes from larger droplets (r_e), not thinner cloud. It is in Aqua, in Terra over the same window and in CLDPROP
    Aqua/SNPP, but not significant with MERRA-2 regimes; the sensitivities span all three labels.
  - NOAA-20: no post-2022 Aqua departure at 3.7 µm; at 2.1 µm Aqua departs +3.7 ± 2.8 % (Liu et al. 2026's bias).
- **Ground check on CERES calibration (G86, BSRN; 2026-11-24; reviewed).** Closed without a result: the ground-pyranometer bound on a
  uniform CERES drift failed its power gate (projected ±0.86 % dec⁻¹ for all sites, ±9.0 for the island-ocean pool, against 0.46).
  The calibration bound stays at G85 (registered: a uniform drift could carry up to 71 % of the southern darkening; G85b's paired,
  descriptive-only figure is 45 %) and ScaRaB (G50-P).
- **Mechanism: did ice clouds thin? (G79, G79b; 2026-11-24; both reviewed).** G79b (tropics as the control, registered after G79's
  failure and labelled as a second attempt) also failed its gate (projected ±2.15 against 1.8); MODIS L3 ice is closed without a result. Untested at the needed size. MODIS Aqua monthly ice optical
  depth, radius, ice water path and ice retrieval fraction on G24's sunlit sample pass the registered checks (the τ·r_e/IWP identity
  does not hold in monthly means; reported, not a stop), but the southern-minus-northern
  ice-optical-depth trend failed the power gate (projected ±2.24 % dec⁻¹ against 1.8; ice clouds alone would need about -3.6). No ice
  trend was printed or inspected; a full-size signal would probably still have shown (about 85-90 % power), but the registered
  precision was not met. Bulk ice-cloud thinning is neither shown nor excluded. Separately, FBCT shows high-topped ice rising and mid-level
  liquid falling at 40-60° S (post-hoc, consistent with a MODIS cloud-top-height shift).
- **Mechanism: is it drizzle / precipitation efficiency? (G77, G77b, G78; 2026-11-24; reviewed).** Not shown either way by the
  passive records. The MODIS/VIIRS drizzle-and-heterogeneity index ln(r_e,2.1/r_e,3.7) on G24's sunlit sample reproduces G24 but its
  southern-minus-northern trend failed the power gate (projected ±0.53 against 0.5): no evidence either way. In one microwave record
  (AMSR2, 2013-2024) the ratio of rain rate to cloud liquid water at 40-60° S does not rise (+0.69 ± 2.88 % dec⁻¹; south minus north
  -2.49 ± 5.55; registered "not present"); but RSS derives rain from the liquid signal through a fixed partition, so this tests a shift
  of the column-liquid distribution, not rain-out microphysics. No fall of cloud water is detected (+1.44 ± 3.61; a fall of the needed
  size is not excluded). A radar test (CloudSat monthly reflectivity-height histograms, Sep 2006-Sep 2016, 1.5 GB) is the remaining
  route. The Pacific excess of the window step is half weather-explained (G38 sector means), so the unexplained part is near-uniform
  in longitude. In the north, observed-ocean model arms step +0.01 to +1.36 W m⁻² between the G65 windows where the observations
  do not (-0.03 ± 0.81), the opposite of the south (G66 table).
- **Does the CCF residual track cloud feedback across models? (G82).** Not beyond the models' own trends: partial r(E_m, SW cloud
  feedback | T_m) = +0.45 at 40-60° S (p 0.060, 19 models; registered "the link is carried by the model's own trend"), -0.25 at 40-60° N,
  -0.10 at 60° S-60° N. G23's exploratory r 0.62 arises mostly because higher-feedback models have larger trends.
- **Latitude-uniform measurement change (G70b) and where the south darkens (G71).** South minus north all-sky ln-albedo step
  -0.42 ± 0.82 %: a uniform change cannot be excluded as the whole. The 40-60° S window step is concentrated at 150° E-150° W
  (south of New Zealand; 16.7 % of the area, 41-50 % of the step): reflected SW there falls 2.2-2.3 W m⁻² more than in the rest
  of the band in EBAF and in Terra and Aqua SSF1deg alone (no geostationary input), so it is not a Himawari-8 or diurnal-
  correction artefact (calibration not tested; sector chosen after seeing EBAF).
- **OMI as an independent radiometer (G67, G67b).** Aura OMI collection 4 (calibrated against Antarctic ice) cannot test the step:
  its 331 nm radiative cloud fraction at 40-60° S has 2.9 % monthly scatter, 2.3 % even after removing what it shares with CERES;
  both registered designs failed their power gates (half-widths 2.7 % and 2.5 % against 0.5-0.9 % needed).
- **What the southern low-cloud change is (G68).** In ice-free 40-60° S ocean, with the clear sky held at its climatology, the full
  unobscured low-cloud SW effect (class mix plus within-type, where MODIS class creep cancels by construction — argued, not tested)
  darkens by +0.89 ± 0.54 W m⁻² at the 2015-16 step (2017-19 vs 2011-14); no trend is detected over 2003-2022 (-0.01 ± 0.37 per
  decade); water vapour above cloud adds only 0.01-0.015 at the step. The within-type term alone (+0.31 per decade) is offset over the
  record by an apparent class-mix brightening, the signature of the optical-depth creep.
- **Where this project and Zelinka et al. (2026) part ways (G59).** Their FBCT target (unobscured low cloud, climatological
  kernels) and their regression are reproduced (all three checks). At 40-60° S their target shows a slight brightening
  (-0.20 ± 0.25 W m⁻² dec⁻¹) against the CERES all-cloud darkening (+0.34 ± 0.36; +0.57 ± 0.42 insolation-normalised); the whole
  gap is the change of class reflectance at fixed amount, which a climatological kernel cannot contain; their method on the CERES
  target gives -0.22 against +0.37 ("fails"), sulphate about 0. At 40-60° N the two agree: their target holds most of the
  darkening and their method reconstructs about half of it, sulphate and SST about equally.
- **Open.** The joint budget closes mostly through width; its calibration term is a desert drift the plateau does not support
  (§19, §21): no unexplained dimming isolated, none excluded. MISR fixes the size only to a factor of about two (§15).

## 1. The FBCT budget splits the darkening into clear-sky, cloud amount and "brightness at fixed type" — robust as arithmetic; the brightness part is mostly a MODIS classification artefact (see 4)

The 2003–2022 absorbed-SW trend (+0.67 W m⁻² dec⁻¹ in CERES FBCT, 60° S–60° N; EBAF +0.70) splits into
clear-sky +0.06, cloud cover/type mix +0.23 (low 0.08, mid 0.13, high 0.01) and brightness at fixed type +0.38
(low 0.24, mid 0.07, high 0.07); residual +0.005 (P1-C). The in-bin optical-depth part of the brightness term is ~0.
The mid/high brightness terms are step-like around 2015–16 (T8), the low term is not. The split closes to +0.005.
Reading the brightness terms as cloud change was wrong: MISR shows most of the low fixed-τ dimming (0.24 of the 0.38 brightness term) comes from a MODIS
drift that moves scenes between τ bins (section 4); the mid- and high-cloud parts were not tested against MISR. The total (+0.675, matching EBAF) is unaffected.

## 2. Low clouds of the same MODIS-retrieved optical depth reflect less, in two CERES instruments — robust as a measurement; the cause is the τ retrieval (see 4)

Direct CERES SSF footprints, 2003–2022, fixed geometry × τ-bin × latitude, ln τ held fixed: low-cloud broadband
albedo falls relative to deep convective clouds (the CERES calibration anchor) by 0.38–0.41 % dec⁻¹ on both Aqua
(FM3) and Terra (FM1). It holds with and without the review correction, with and without bin × calendar-month
effects, and for 2003–2019 (before Terra's orbit drift). The pre-registered CERES/MODIS ratio test (P1-E) is met
on both satellites (low − DCC Q645: Aqua −0.60, Terra −0.51 % dec⁻¹).

## 3. The tested droplet-size and water-vapour changes do not produce it (RRTMG) — supported (consistent with the instrumental explanation in 4)

RRTMG at fixed retrieved τ: the observed in-bin r_e growth and expected water-vapour growth give ≲ 0.1 % dec⁻¹
(P1-D), against 0.4–0.6 observed. About 60 % of the Aqua low-cloud broadband loss has no counterpart in any MODIS
band (NB2BB diagnostic); the same split is not interpretable on Terra (its MODIS bands drift).

## 4. Its cause: mainly a MODIS drift acting through the τ binning, not CERES and not physics — supported (MISR, Terra, pre-registered rules on unit-consistent metrics)

- **MISR (G1b, G1j; unit-consistent rerun 2026-10-31).** In 5.1 M Terra footprints matched to MISR, an independently
  calibrated imager, 2003–2019:
  - *MODIS brightens on low clouds relative to MISR:* +0.41 [0.18, 0.62] % dec⁻¹, low − DCC. Retrieved τ creeps up, so
    a fixed MODIS-τ bin holds thinner clouds over time.
  - *CERES vs MISR on the same scenes: not significant:* −0.12 [−0.32, +0.05]. At MISR-defined scenes, CERES
    reflectance shows no significant low − DCC trend (−0.12 [−0.33, +0.05]).
  - *Binning share:* 0.74 [0.40, 1.19] of CERES's fixed-τ dimming. G2 branch by the pre-registered rule: **M**.
  - *2003–2022 sensitivity* (Terra orbit drift from 2020): a CERES part appears (−0.17 [−0.30, −0.05]), making it
    Mixed (CERES weight 0.46).
  - *Limits:* Terra only (Aqua inferred); relative drifts with MISR assumed stable (its 866/672 ratio rises at fixed
    MISR scene, unexplained); wide CIs.
  - *Withdrawn along the way:* "MODIS and CERES both drift" (mechanical M1), "CERES carries 0.43–0.56" (mixed radiance
    and reflectance units). Recorded in `docs/analysis_plan.md`.
- **Not a spectral calibration residual (P1-H, pre-registered).** A residual in the CERES wavelength-dependent
  degradation correction can explain only ~15 % (upper 95 % ≤ 24 %) of the low − DCC contrast, on both satellites, in
  every loss shape and specification: low clouds and DCC reflect almost the same spectrum (κ ≈ 0.06).
- **Ordered by scene radiance (G1g, 2026-10-30; post-hoc after the pre-registered statistic proved ill-conditioned).**
  - Across 13 low-cloud cells (τ bin × sun angle), the dimming grows as the scene gets dimmer: −0.27 to −0.33 % dec⁻¹
    at the brightest cells, −0.7 to −1.2 at the dimmest, on both satellites.
  - Only a radiance-dependent measurement error, c (1 − L/L_DCC), is not rejected (Aqua p = 0.07, Terra p = 0.20;
    c = −0.89 and −0.82 % dec⁻¹).
  - Rejected on both satellites (p ≤ 0.007): droplet absorption (would need ~0.8 µm dec⁻¹ of r_e growth, observed ~0.1), above-cloud
    vapour (~18 % dec⁻¹), sub-footprint heterogeneity, a spectral residual, and a common MODIS gain drift.
  - Cells of equal radiance but different τ and sun angle dim alike; radiance is collinear with τ and sun angle,
    so a joint fit cannot separate them.
- **What is at stake (G1d, pre-registered, 2026-10-30).** If CERES carries the effect on every scene, it would make
  +0.44 to +0.48 W m⁻² dec⁻¹ of the +0.675 absorbed-SW trend spurious (about two-thirds; on the fitted ocean scenes
  alone, without extrapolation, 0.19–0.21). It would fit the fixed-type brightness + clear-sky terms
  (S = 1.07 [0.68, 1.91] Aqua, 0.99 [0.66, 1.72] Terra). Neither the budget nor NCEI ocean heat uptake excludes it.
  The corrected 2005–2019 CERES EEI trend is ≈ 0 [−0.33, +0.35] against NCEI +0.41 [0.07, 0.77]: overlapping, but in
  tension. Conditional, not a detection.
- **Where and when (G1i, pre-registered, 2026-10-30).** The amplitude does not change with season (p 0.09 Aqua, 0.41
  Terra). The latitude test is underpowered by its own rule. But the pre-registered NH − SH contrast excludes 0 on
  both satellites: NH low clouds dim more at the same radiance (Aqua −0.89 [−1.47, −0.39], Terra −0.42 [−0.86,
  −0.01] % dec⁻¹). A radiance-only error does not predict that; an NH-concentrated physical cause would. The
  model-free variant is not significant, so this is a lead toward "error plus a physical NH component", not a result.
  MISR could not test it (G1b-NH not informative: the Terra matched sample shows no significant NH − SH difference).
- **NOAA-20.** FM6 (2018–2025) shows no low-specific contrast, but over 2018–2022 no instrument resolves the
  contrast, so NOAA-20 is uninformative at this record length.

## 4b. Aerosol does change low-cloud albedo at fixed optical depth (IMO2020 natural experiment, G4) — supported (post-hoc split of a pre-registered test)

- After the 2020 ship-fuel sulphur cut, the SE Atlantic shipping corridor's N_d fell by ~6 % relative to the rest of
  the box: ΔlnN_d = −0.061, placebo p = 0.061 after the review corrections (marginal).
- Its fixed-type low-cloud albedo fell by 0.00066 relative to the box, and total albedo by 0.0041 (values after the review corrections). Both exceed all 115
  placebo windows.
- Post-hoc split: about 70 % of the fixed-type change is at fixed in-bin τ (SE Atlantic −0.00048 ± 0.00010, NE Pacific
  −0.00039 ± 0.00017, p 0.017). That is
  d ln A/d ln N_d ≈ 0.05, compatible with standard droplet absorption (0.036) within the first-stage uncertainty.
- A smooth instrument error cannot produce this corridor-specific step.
- The pre-registered sensitivity test itself was inconclusive (noisy first stage). The NE Pacific and N Atlantic were
  uninformative (no first stage), and so was the Red Sea re-routing (no first stage in monthly 1° data).

## 4c. What each reading implies for the energy budget (G2, pre-registered, all branches)

- CERES as measured: dN/dt ≈ dF/dt over 2003–2022, so the trend budget implies very weak feedback, λ 0.64
  [−0.47, 1.92] (90 %) or [−0.68, 2.24] (95 %) W m⁻² K⁻¹, negative lag-1 floored at zero (G47 correction, scripted 2026-11-24 in
  `outputs/g2/split.json` → `part_B_g47_floored`; the registered unfloored 90 % interval was [−0.15, 1.62]).
- In-situ IAP heating: λ 1.29 [0.48, 2.49] (90 %) or [0.34, 2.81] (95 %), floored; registered unfloored [0.71, 2.29].
- Removing a full-size CERES artefact: λ 2.83, implausibly strong. Removing the fitted-scenes part (~0.2): λ 1.59,
  which matches the in-situ budget.
- **Superseded (mixed-unit metrics): Mixed, CERES weight 0.57:** CERES artefact 0.26 W m⁻² dec⁻¹, physical part 0.41 of
  the +0.675, λ 1.89 (2003–2022) / 1.55 (2001–2024). That matches the in-situ IAP budget (1.3–1.9).
- **The branch the unit-consistent G1b/G1j selects (M, 2003–2019):** no CERES flux artefact, so CERES as measured holds
  (λ 0.63). The CERES-vs-in-situ tension (IAP λ 1.30) is therefore not explained by the scene-dependent error. With
  the 2003–2022 Mixed sensitivity (CERES weight 0.46): λ 1.63.
- A 20-year trend λ is not climate sensitivity (pattern effect). Only the differences between branches are the result.

## 5. The CCF framework cannot attribute the brightness term — robust (now explained: that term is mostly an imager artefact, section 4)

Local CCF regression (SST, EIS, T_adv, RH700, ω700, WS + aerosol) reconstructs 5 % (ERA5) / 17 % (MERRA-2) of the
low-cloud brightness trend with no out-of-sample skill; the aerosol contribution changes sign across pre-listed
aerosol variants (P1-B). The total-trend difference from Ceppi et al. 2026 comes from their EIS-dataset spread; G5–G6
(section 7) show which EIS is right.

## 6. The aerosol-forcing camps disagree because of the size of the aerosol change, and the N_d decline is real — supported

Stage 0b-swap: the ~8× gap between the CCF/sulfate camp (+0.025) and the N_d camp (+0.205 W m⁻² dec⁻¹) sits 62-84 %
in ΔX, depending on which of the two registered swaps is used for the log split (84 % with the A-sensitivity on B's change,
62 % the other way; review 2026-11-24). The MODIS N_d decline is ~6× larger than the sulfate-AOD decline implies; pooled k (per-box k unstable).
P1-G (pre-registered): SNPP VIIRS reproduces the Aqua MODIS N_d decline with the same algorithm and orbit
(2012–2023, −9.3 vs −9.4 % dec⁻¹; difference −0.21 ± 0.87 under the current interval rule, floored AR(1) ×1.5; registered ±0.58). So the gap is a real mismatch between the cloud-droplet
response and reanalysis sulfate.

## 7. Meteorology explains about a fifth of the low-cloud darkening (up to about half in the pre-homogenisation G6 sample variants), once the stability trend is checked against radiosondes — supported (G5, G6, G6b, G7 pre-registered; robustness checks post-hoc, labelled)

- **Homogenised radiosondes (G6b, pre-registered, 2026-11-05).** CUON adjustments (457 stations) raise the sonde T700
  trend from +0.353 to +0.376 K dec⁻¹. The verdict is unchanged ("sondes favour the reanalyses"), and the sounders
  are further from the sondes:
  - AIRS −0.148 [−0.165, −0.131] K dec⁻¹;
  - CLIMCAPS −0.061 [−0.077, −0.045] K dec⁻¹;
  - JRA-3Q now also too cold (−0.033);
  - ERA5 and MERRA-2 consistent.

  The sonde-consistent reconstruction falls to **0.051 of 0.258 (about a fifth)**; 0.082 (about a third) if JRA-3Q is counted
  as consistent, which it is under a network-mean moving-block interval (post-run audit 2026-11-24; the rejection of both sounders
  holds under every interval tried, except at 40-60° S, where 9 stations reject neither). The adjustments are derived from
  reanalysis departures, so ERA5's agreement is partly built in; the sounder rejection is not. The sounders are
  rejected in every sample. In the marine sample ERA5 is slightly warm (+0.038).
- G6, G7 and G8 were regenerated from the restored data on 2026-11-05 and reproduce the committed outputs to
  ≤ 1.4 × 10⁻⁷.

- **Reproduction (G5, 40 members).** On the Ceppi et al. 2026 low-cloud SW CRE target (ours 0.258 ± 0.052 W m⁻² dec⁻¹, 1σ standard error, ±0.103 as a 95 % AR(1) interval; theirs 0.22; the excess is located in the insolation-normalisation step but not explained by any
  stated choice), the ridge CCF ensemble reproduces their reconstruction: 0.155 ± 0.100 against 0.17. The spread is
  almost entirely EIS (r = 0.99).
  - With reanalysis EIS (ERA5, MERRA-2) the reconstruction is 0.05; JRA-3Q 0.14.
  - With IR-sounder T700 (CLIMCAPS, AIRS v7) it is 0.23–0.30.
  - The aerosol CCF term is ≤ 0.032 in every member.
- **Radiosondes decide (G6, 460 IGRA2 stations, 2003–2024).**
  - The sonde T700 trend is +0.35 K dec⁻¹. The reanalyses agree within ±0.02 (pre-registered verdict: "sondes favour
    the reanalyses").
  - AIRS v7 is 0.13 K dec⁻¹ too cold and CLIMCAPS 0.04 too cold, up to 0.18 and 0.08 in the tropics.
  - The station sample carries 52–74 % of the sounder-minus-reanalysis difference over the open ocean.
  - **The sounder rejection is robust; the reanalysis verdict is not.** Both sounders are too cold in every sample
    and check.
    - Pre-registered samples: all, marine, |lat| ≤ 35°, known elevation.
    - Post-hoc, labelled: 00 and 12 UTC separately, and medians.
    - Under the marine sample and the medians, ERA5 (and for medians also MERRA-2) is slightly warm, with CIs
      excluding 0. The rule would then give "undecided", with a consistent-source reconstruction of 0.10–0.14.
  - Post-hoc, labelled: tropical T700 warms 1.1× the surface in sondes, ERA5 and MERRA-2, and 0.99× in JRA-3Q (moist
    adiabat 1.2), but 0.76× in CLIMCAPS and 0.41× in AIRS.
  - The sondes are independent of both sounders. The reanalyses assimilate the sondes, so their agreement is partly
    built in; the rejection of the sounders is not.
- **Consequence.**
  - With sonde-consistent stability, the CCFs reconstruct 0.082 of the 0.26 in G6 (primary sample; 0.10–0.14 under the
    marine, known-elevation and median variants), and 0.051 of 0.258 after homogenisation (G6b, above). EIS rose and
    should have brightened low clouds, offsetting most of the SST-driven darkening (0.16).
  - Ceppi et al.'s "reconstruction explains most of the trend" rests on averaging in the sounder members that the
    sondes reject.
  - If the known-elevation station sample is used instead, the verdict is "undecided" (ERA5 slightly warm) and the
    reconstruction 0.14 (JRA-3Q only: after the Urumqi coverage fix of 2026-11-24 MERRA-2 is no longer consistent in this sample,
    D +0.020 [+0.004, +0.037]; it was 0.10 with MERRA-2 and JRA-3Q). The sounders are excluded in every variant.
- **The unexplained 0.2 is not where sulphate fell (G7).**
  - The residual is uncorrelated with the CAMS or MERRA-2 sulphate-AOD decline (r ≈ 0.05, rotation p ≥ 0.39).
  - It is largest at 45–55° S, where the CCFs predict brightening, with a second maximum at 35–55° N.
  - Post-hoc, labelled (`outputs/g7/zonal_target_trends.json`): the target's 45–55° S darkening is 0.46 over the full
    record, 0.47 in Terra+Aqua alone (to Apr 2022) and 0.67 to 2019. It is neither a NOAA-20 merge artefact nor the
    2023 event.
  - So the residual does not read as an under-estimated sulphate effect.
- **Not local or circulation meteorology either (G8, pre-registered).** In 42.5–57.5° S, neither a 9 × 9 CCF domain
  (residual −9 %) nor a SAM index (−2 %, although SAM rose +0.46 σ dec⁻¹) explains the residual (0.43 W m⁻² dec⁻¹
  per box against an observed 0.30). With the G6b members (post-hoc), the residual is 0.51 and the verdicts are
  unchanged.
- **Nor storm tracks, cold-air outbreaks, sea ice, sea salt or dust (G9, pre-registered, 2026-11-05).**
  - Each was added to the CCF model; none reduces the residual by ≥ 20 %.
    - Storm track (2–6-day v′², ERA5): 0 %, although storminess rose about 4 % dec⁻¹.
    - MCAO index: 3 %.
    - Sea ice: −3 %.
    - Sea salt: −2 %.
    - Dust: 11 %.
    - All jointly: 4 %.
  - It is not a land artefact (ocean-only 0.44) and not the NOAA-20 merge (Terra+Aqua only 0.39).
  - EBAF confirms the darkening (40–60° S total SW CRE +0.84 ± 0.37; +0.59 ± 0.33 without insolation normalisation).
    EBAF shares CERES calibration, so this is not independent of CERES.
- **The SH mid-latitude darkening is not only low cloud (G10, pre-registered, 2026-11-05).**
  - At 40–60° S the total-cloud SW CRE trend is +0.72 ± 0.35 (FBCT). The low-cloud target is +0.30 (41 %).
  - By cloud-top class: low +0.25 ± 0.28, mid + high +0.47 ± 0.29.
  - The mid/high split is not robust: relative to MISR stereo, MODIS moves cloud from mid to high (G11, post-hoc
    paired test).
  - For total-cloud CRE, the CCFs predict brightening (−0.26), so the residual is +0.98 W m⁻² dec⁻¹. The storm track
    does not reduce it (−4 %).
- **Cloud glaciation is not supported by the lidar record (G12, pre-registered, 2026-11-10; reviewed).**
  - The MODIS-based lead (residual largest where the low-cloud liquid fraction falls; G9 D2) is not confirmed by
    CALIOP lidar phase. Night, 2006–2018: r = +0.13, p 0.33; robust to grid-edge handling.
  - CALIOP and MODIS phase trends disagree (r = −0.04). Which instrument is wrong is not established.
  - In CALIOP, 40–60° S low clouds became more liquid (+0.025 ± 0.010 dec⁻¹), which argues against glaciation.
    Lidar caveats: cloud tops only, oriented-ice misclassification, declining laser energy.

## 8. Sonde-checked meteorology explains a minority (0.25–0.41) of the all-cloud SW darkening, and does not explain the mid-latitude darkening — global fraction supported; mid-latitude sign failure robust (G13, G14, G17, G18, G21 pre-registered; G17f post-hoc)

- **Target.** All-cloud SW CRE (FBCT42 clr − all, Terra+Aqua merged with NOAA-20, insolation-normalised), Jul 2003–Jun
  2024. Trend **+0.541 W m⁻² dec⁻¹** (60° S–60° N scaled to the global area).
- **Reconstruction.** The G5 ridge CCF ensemble with the G6b-consistent EIS (ERA5, MERRA-2; 16 members) reconstructs
  **+0.148**: a fraction of **0.27** (member range 0.07–0.43; dividing by the synthetic recovery ratio gives 0.22–0.25,
  G17a rerun). Verdict: **"meteorology explains a minority"**. The G5 code-path check reproduced exactly.
  - The rejected sounder EIS members give 0.79 (AIRS 0.94, CLIMCAPS 0.65).
  - The choice of stability record therefore decides between "about a quarter" and "about three-quarters".
- **Where.**
  - The tropics are reproduced as a whole: 20° S–20° N 0.99, but 0–20° N 1.75 and 20° S–0 0.72.
  - The mid-latitudes of both hemispheres are not. With the stability term the CCFs predict brightening there: 50–60° S
    −0.53 vs +0.60 observed; 40–50° N −0.14 vs +0.90. Without it they predict +0.11 (S) and +0.02 (N) against +0.72 and
    +0.62 observed (G21, T21a); in neither case is the darkening reproduced.
  - Globally, SST-driven darkening (+0.19) is offset by EIS-driven brightening (−0.22).
- **The residual** is not sulphate-patterned (r ≤ 0.08) and is larger in the SH.
- **Energy budget (trend ratio, not an equilibrium feedback).**
  - Observed all-cloud SW CRE change per K of GMST trend: 2.1 W m⁻² K⁻¹.
  - Meteorology-reconstructed: 0.58 W m⁻² K⁻¹.
  - A trend-inferred SW cloud "feedback" is therefore mostly not the CCF-mediated response. The GMST trend alone
    carries about ±30 %.
- **Robust (G14, pre-registered, reviewed).**
  - With EBAF as target: 0.26 [0.09, 0.43].
  - Terra+Aqua only (no NOAA-20 merge): 0.19.
  - Trained on 2003–2012 only, the CCF models predict where the 2013–2024 darkening occurs (spatial r 0.70), so the
    method has out-of-sample pattern skill. The global fraction it reproduces out of sample is set by the stability
    input: sonde-consistent 0.23 vs sounder 0.51 for all cloud.
  - The darkening accelerated: 2013–2024 all-cloud +0.97 W m⁻² dec⁻¹.
- **How far the global fraction depends on choices (G17, 2026-11-10).**
  - Without the S̄/S normalisation: observed +0.487, fraction 0.38 [0.13, 0.57]. One member exceeds 0.5, so the G13
    rule gives **"mixed"** for this version; the "minority" verdict depends on the normalisation.
  - Interpolated to zero sonde mismatch across the 5 EIS sources: 0.25–0.41 over 8 raw and homogenised sonde samples (0.25–0.40 before the Urumqi coverage fix, G17e rerun 2026-11-24).
  - Synthetic recovery: ratio 1.14 (member range 0.87–1.76), no attenuation; post-hoc with 5 seeds 1.13 with in-sample
    noise and 1.21 with CV-RMSE noise, so the method may inflate by 9–25 %.
- **The robust part: the mid-latitude sign (G17b, G17f, G18).**
  - 40–60° band means: observed +0.72 (S) and +0.62 (N). None of the 40 members reconstructs more than +0.03 in
    either band, whatever its EIS source (G17f, post-hoc tabulation).
  - The same holds without normalisation (raw target, primary members: 40–60° S −0.21, 40–60° N −0.16).
  - The model is skilful there out of fold: CV R² 0.36 (S) and 0.48 (N), 12-month running-mean r 0.58 and 0.68 (G18
    "skilful" in both). The mid-latitude trend failure is therefore not a lack of skill.
  - |lat| > 40° holds 28 % of the 60° S–60° N darkening.
  - Sounder members reach high global fractions mainly via the tropics: AIRS reconstructs 1.09 at 20° S–20° N, against
    0.52 observed.
  - The residual (observed − reconstruction) trend is significant in both bands (G21, T21e): +1.080 ± 0.232 W m⁻² dec⁻¹
    (S; bootstrap 95 % [0.880, 1.295]) and +0.951 ± 0.204 (N; [0.743, 1.165]).
  - The failure holds over ocean in both hemispheres (G21, T21c): observed +0.700 ± 0.355 (S) and +1.099 ± 0.489 (N)
    against reconstructed −0.384 and −0.242. The northern claim is restricted to ocean because the observed northern
    land trend is not significant (0.25 ± 0.48), not because the reconstruction succeeds there (−0.38).
  - On raw fluxes in the sunlit half-year (G21, T21d; Oct–Mar S, Apr–Sep N) it holds in the north, observed +1.094 ± 0.554
    against reconstructed −0.073; in the south +0.541 against −0.309, but with the residual autocorrelation allowed for
    (G47 review) the interval is ±0.54 or wider, so the registered "holds" does not hold there.
  - The kernel-derived cloud SW term (Kramer decomposition, Jul 2003–Jun 2023) is positive in both bands (G21, T21f):
    +0.412 ± 0.313 (S) and +0.801 ± 0.390 (N).
- **Mid-latitude residual controls on the all-cloud target (G17d).** At 42.5–57.5° S, no control reduces the residual
  by more than 8 %; at 42.5–57.5° N, by more than 12 %. The two pre-registered southern joints do not explain it
  either: G9 T6 (storm, MCAO, sea salt, dust, sea ice) 1 % and G15 (chl, OM, BC) 14 %, both "does not explain". The
  eight-field joint (10 % S, −32 % N) was not pre-registered.
- **Not N_d-patterned (G17c):** r = 0.05, rotation p = 0.82.
- **Mostly cloudy-sky, not clear-sky (G19, reviewed).**
  - At 40–60° N, clear-sky reflection fell, and the all-sky reflected-SW decrease is +1.14 ± 0.36.
  - At 40–60° S, the band-mean clear-sky term is ≈ 0, but that is a cancellation. On complete cells (40 to ~57° S),
    clear-sky is +0.15 ± 0.20 of a CRE trend of +0.67 (share 0.23, "partial" by the rule); the all-sky part is
    +0.52 ± 0.31.
- **Limits.**
  - The CCF set was built for low clouds; mid and high clouds rely on ω700 and RH700.
  - The sensitivities come from interannual variability.
  - The all-cloud target is CERES-only.

## 9. The mid-latitude cloud darkening is in the upper tail of CMIP6, and the models simulate no forced darkening — supported (G20 pre-registered, reviewed; ESGF extension to 47 models as registered; joint counts post-hoc)

- **Observed (EBAF Ed4.2.1, Jul 2003–Jun 2024, raw fluxes, W m⁻² dec⁻¹).** C = clear-sky − all-sky reflected SW
  (positive = darkening) = all-sky term A + clear-sky term K. 40–60° S: C +0.644 ± 0.346, A +0.579 ± 0.333,
  K +0.065 ± 0.256. 40–60° N: C +0.617 ± 0.458, A +1.157 ± 0.385, K −0.539 ± 0.416.
- **Models (ssp245, one member per model).** 22 models with all variables in the Pangeo archive, plus 25 of 27 models
  found on four ESGF nodes with a common member (N = 47; E3SM-1-1 and MIROC-ES2H not obtained). The multi-model mean of
  C is +0.025 (95 % CI −0.077, +0.127) in the south and +0.020 (−0.162, +0.201) in the north: no forced darkening in
  either band. For the Pangeo 22 alone: +0.056 and +0.083.
- **Rank (N = 47).** The observation ranks 4th of 48 in the south (ACCESS-CM2, BCC-CSM2-MR, TaiESM1 at or above it) and
  7th of 48 in the north (ACCESS-ESM1-5, CIESM, KACE-1-0-G, NorESM2-LM, NorESM2-MM, TaiESM1). z = 2.36 (S) and 2.51 (N), with
  σ_int from CanESM5 alone (the median SD of the Pangeo large ensembles, unchanged). Verdict by the rule: "upper tail"
  in both. For N = 22 the ranks were 3rd and 2nd of 23, z 2.24 in both.
- **Sensitivities (no decision).** N = 47: insolation-normalised (observed +0.893 S, +0.624 N): "upper tail" in both
  (z 4.06, 2.79; for N = 22 the north was "outside CMIP6", z 2.69). With the 11 models that fail the insolation check (iii)
  excluded (not pre-registered; N = 36): z 2.47 (S) and 2.70 (N), same verdicts. Pangeo sample of 22 only (the extension
  does not include these scenarios): ssp370 upper tail in both (z 2.68, 2.28); ssp585 upper tail in the south (z 2.15),
  within CMIP6 in the north (z 1.64, rank 5); piControl (21 models, 1008 segments): 1.4 % (S) and 0.6 % (N) of segments
  reach the observation.
- **Post-hoc joint counts (after the band results; no rule).** At or above the observation in both bands at once: 1 of 47
  models (TaiESM1; 0 of 22 before), no CanESM5 member and 1 of 1008 control segments. A description, not a test.
- **Not confined to mid-latitudes (N = 47):** 20° S–20° N (+0.653 against +0.228, z 2.55) and 60° S–60° N (+0.650
  against +0.207, z 5.87) also darkened faster than the multi-model mean (for N = 22: +0.255 for both bands, z 5.22 at
  60° S–60° N).
- **Reading.** With the full sample the single-band rank weakens (north: 2nd of 23 → 7th of 48); the evidence that the
  observed darkening is not the forced response is the multi-model mean near zero in both bands, and one model in 47
  darkening in both bands by as much as observed.
- **Limits.**
  - Review defect, kept by the registered rule: CIESM's 40–60° N trend (+2.03) comes from a step of clear-sky reflected
    SW at the join of historical and ssp245. Without it (post-hoc, N = 46) the north is rank 6 of 47, z 2.69, verdicts
    unchanged. The southern count of 3 is 3 or 4 depending on the weighting.
  - ssp245 is not the realised forcing; σ_int comes from one model; one member per model, and model families are
    counted separately; several models hold 40–55 members on ESGF and were not fetched.
  - The insolation check failed for 7 of the 22 Pangeo models for reasons that do not bear on the C trends. The
    sensitivity that excludes them was not pre-registered and is withdrawn as evidence: it removes the two models above
    the southern observation and turns that verdict into "outside CMIP6".

## 10. A regime-area decomposition cannot tell displacement from dimming in place; the observed mid-latitude trend is a mixture — supported (G22 pre-registered, reviewed)

- **Replication (Part A; Tselioudis et al. 2025, values read from the preprint).** "Not replicated" by the rule, on one
  number: the northern zone trend 0.358 against 0.44 misses the 0.08 tolerance by 0.002 (the preprint used EBAF Ed4.2,
  this repository holds Ed4.2.1). Area terms dominate the mid-latitude zones here as there (N 0.467, S 0.439).
- **Part B: "does not discriminate".** Synthetic fields of known cause, F = area term / zone trend: dimming in place
  0.624 (N) and 1.603 (S); with interannual noise 0.546 and 1.146; pure displacement 0.722 and 2.701. A large area term
  is produced by dimming in place as well as by displacement.
- **Part C: both hemispheres "mixed"** (the method check passed: a synthetic 1.0° displacement is recovered as 1.14°,
  synthetic dimming gives none).
  - 40–60° N: weakening ε 0.011 [0.004, 0.020] per decade, displacement δ 0.306 [0.183, 0.434]° poleward per decade.
    Contributions to the band trend 0.617 [0.140, 1.137] W m⁻² dec⁻¹: weakening 0.544 [0.183, 1.024], displacement
    0.182 [0.109, 0.259]; remainder −0.109 [−0.346, 0.128].
  - 40–60° S: ε 0.003 [−0.001, 0.008], δ 0.187 [0.037, 0.358]°. Band trend 0.644 [0.280, 1.020]: weakening 0.236
    [−0.084, 0.576] (not significant), displacement 0.256 [0.050, 0.490]; remainder 0.153 [0.017, 0.286].
  - The displacement rates are small (0.2–0.3° per decade) and over-estimated by about 14 % (review); the northern
    "mixed" verdict survives the correction narrowly (c_s 0.160 against a threshold of 0.154).
- **Amount or per-cloud (Part D, descriptive).** Cloud-amount and per-cloud parts of the band trend: N 0.273 and
  0.395; S 0.062 and 0.587, so in the south nearly all of the trend is per cloud. For Jul 2003–Dec 2019 the northern
  band trend is only 0.247 (southern 0.639).
- **Storm track (Part E, descriptive).** The centroid of 2–6-day v′² at 850 hPa over 30–60° S moved poleward by
  0.165 ± 0.100° per decade.
- **Limits.**
  - The pattern fit explains a minority of the trend-map variance (R² 0.38 N, 0.22 S).
  - The southern sensitivities disagree: the zonal-mean fit alone would meet the displacement rule (c_s 0.336,
    c_w 0.129), the ice-free ocean fit to 69° S gives a negative displacement (δ −0.097); neither has an interval, and
    the fit with a free intercept is unstable.
  - The Part E trend is a lower bound (the stored field stops at 60° S).

## 11. The southern residual is larger than any CMIP6 model's reconstruction error; the northern one is not separable from the method's error — supported in the south, weak in the north (G23 pre-registered, reviewed; calibrated prediction post-hoc)

- **Test.** The G13 method applied inside 20 CMIP6 models (historical + ssp245, one member each, six factors without
  aerosol), where target and predictors come from one world: E_m = model trend T_m − reconstruction R_m, against the
  observed E_obs from the same six-factor fit. W m⁻² dec⁻¹, Jul 2003–Jun 2024.
- **40–60° S.** E_obs 1.119 exceeds every model's error (largest 0.599; rank 1 of 21; z 6.06): "outside the
  perfect-model error range". The method reconstructs the models' trends there (r 0.938, RMS error 0.296).
- **40–60° N.** E_obs 0.837, rank 2 of 21 (MRI-ESM2-0 0.868), z 2.04: "upper tail". The method is "partial" there
  (r 0.568, RMS 0.368), and three of 20 models fail in the observed way (a darkening reconstructed as a brightening,
  error ≥ 0.5).
- **Bias.** In models the six-factor method under-predicts darkening by 0.262 [0.196, 0.328] (S) and 0.224
  [0.083, 0.364] (N). The bias-corrected residuals, which are the ones to quote, are **0.856 (S) and 0.614 (N)**.
  Without the EIS term the models show no bias (0.002, 0.069) and the observed residual is 0.58–0.61 (S; largest
  model error 0.399) and 0.53–0.60 (N; rank 3–4 of 21).
- **Control.** 20° S–20° N: E_obs 0.035, rank 12 of 21, in the middle of the model errors.
- **Post-hoc.** Predicting the trend from the models' T–R relation at the observed R gives −0.229 ± 0.126 (S) and
  0.000 ± 0.315 (N) against the observed 0.718 and 0.619 (t 7.51 and 1.97). For a darkening of the observed size the
  models' own method error would be 0.467 ± 0.092 (S) and 0.635 ± 0.222 (N): the southern residual is far above it (z
  7.10), the northern one is not (z 0.91).
- **Limits.**
  - Verification (iii) was not met as registered: a synthetic target with noise is recovered with an error of up to
    0.13 (mean +0.04 to +0.05), which the 10 % rule cannot pass where the true trend is near zero; without noise the
    recovery is exact.
  - The models' predicted brightening comes from the SST term (−0.148 S, −0.304 N) and the observed one from the EIS
    term (−0.465 S, −0.192 N); no model has an EIS contribution of the observed size, so the method is not tested for
    an EIS trend that large.
  - Model predictors are exact; the observed ones are reanalyses (EIS is tested against radiosondes in G6).
  - One member per model; models share components; 20 of the 22 registered models.
  - The method's error in models grows with the model's own trend (r 0.82 S, 0.76 N) and, in the south, with its SW
    cloud feedback (r 0.62, exploratory).

## 12. Droplet number fell at 40–60° N by enough to account for the band-mean darkening, but pattern and timing do not confirm it; in the south the droplet term is at most half and instrument-dependent; no liquid-water change detected — north candidate, south open (G24 pre-registered, reviewed; instrument splits post-hoc)

- **Test.** Liquid-cloud N_d, τ, r_e and τ·r_e (water) over the ocean boxes of each band, sunlit half-year, Jul
  2003–Jun 2022, Aqua MODIS; the Twomey term P = −S K (1/3) x′_N with K from the FBCT cloud-type fluxes, against the
  trend O of the CERES cloud effect on the same boxes and months. % dec⁻¹ and W m⁻² dec⁻¹.
- **40–60° N.** N_d −8.5 ± 2.1 (3.7 µm: −6.4 ± 1.9; VIIRS agrees with Aqua). P +0.85 ± 0.21 against O +0.81 ± 1.17:
  "accounts for in the band mean, not confirmed". Not confirmed because the box pattern of P does not follow that
  of C (r 0.30, p 0.42) and because P is steady while the darkening is concentrated after 2019, where the droplet
  term gives 0.23 [0.06, 0.39] of the change (VIIRS).
- **40–60° S.** N_d −2.9 ± 1.3 (3.7 µm: −1.4 ± 1.1). P +0.27 ± 0.12 against O +0.55 ± 0.76: "contributes" (0.48);
  patterned (r 0.47, p 0.014) but instrument-dependent (Aqua − VIIRS +2.2 ± 1.5; Terra 2.1 µm rises by 4.5 ± 1.5).
- **Water.** τ·r_e: −0.01 ± 0.91 (S), −0.68 ± 1.13 (N): no change detected.
- **Post-hoc.** Terra and Aqua disagree in the 2.1 µm r_e and agree at 3.7 µm (to Jun 2019, N_d from 3.7 µm: north
  −6.1 and −4.6; south −1.25 and +0.14, neither different from zero). Aqua and VIIRS disagree in τ, not in r_e.
- **Limits.**
  - O is not different from zero on the half-year sample; P/O in the north is 2.4, 1.05 and 0.55 for windows
    ending Jun 2021, 2022 and 2024.
  - The measured albedo sensitivity is half the analytic α(1−α); with the analytic one both bands are "accounts for"
    (P +0.52, +1.57). No coding cause; the interval of P excludes it.
  - A 1 % dec⁻¹ reflectance drift is 34 % (S) and 12 % (N) of the N_d trend.
- **Lead.** In the south the mean τ fell (−0.99 ± 0.81) and the log-mean τ did not (+0.24 ± 0.70): a loss from the
  optically thick tail; to be tested on the optical-depth histograms (G25).

## 13. In the north the darkening is a loss of optically thick low cloud; in the south cloud amount did not change and the per-cloud darkening cannot be split, because the imager optical depth creeps — north supported as a lower bound, south open (G25 pre-registered, reviewed; optical-depth trends post-hoc)

- **Test.** Exact split of the trend of the SW cloud effect, from the CERES flux-by-cloud-type product (42 types),
  into total amount, redistribution between optical-depth classes, and the flux of the types. Jul 2003–Jun 2024,
  W m⁻² dec⁻¹.
- **40–60° N** (O +0.61 ± 0.36). Redistribution between optical-depth classes +0.34 ± 0.16 (0.56 of O), with the
  amount of cloud at τ > 23 falling by 0.26 ± 0.15 pp dec⁻¹, mostly low-topped; type fluxes +0.70 ± 0.22, of which
  0.44 is the fall of the clear-sky flux seen through cloud; amount +0.13 ± 0.19 (not detected). "Thick-cloud route,
  radiatively confirmed" (fragile: G47 review, it survives the annual-mean interval by 0.004 and flips with a 1.17× wider
  interval). After 2019 (+1.0 ± 0.8) amount, thickness and type flux each give about 0.4.
- **40–60° S** (O +0.71 ± 0.36). Amount −0.05 ± 0.15; redistribution −0.39 ± 0.23 (cloud moved to thicker classes;
  mean ln τ +1.4 ± 1.3 % dec⁻¹); type fluxes +1.02 ± 0.52. The two last parts have opposite signs; their sum is
  +0.63 ± 0.27. The reflected flux of 38 of 42 cloud types fell.
- **Meaning (corrected).** The southern pattern is the τ-binning artefact of sections 1, 2 and 4, now seen at
  40–60° S: the MODIS optical depth creeps up against MISR, so a fixed bin holds thinner cloud over time, while
  CERES shows no drift against MISR. The split between redistribution and type flux is biased by it in both bands;
  the sums (+0.63 S, +1.04 N) are not. In the south the amount did not change; whether the optical depth fell cannot
  be read from this product. In the north the thick-cloud loss is a lower bound.
- **Not a result.** With the binning share of section 4 (0.74 [0.40, 1.19], low cloud, 60° S–60° N, Terra) applied to
  the bands, the optical-thinning term would be about +0.37 (S) and +0.86 (N). The share is not measured in the bands.
- **Consequence.** The "no change in liquid water" of section 12 does not exclude a fall of the size of the creep.
- **Limits.** Same categories with Terra + Aqua alone. Six optical-depth bins; within-bin shifts sit in the type
  fluxes (found small: −0.03 and −0.14 % dec⁻¹). Layer classes are MODIS cloud-top pressures.

## 14. Microwave cloud liquid water did not fall in either band, but the sensors disagree by about 3 % dec⁻¹ — water route not supported, not excluded (G26 pre-registered, reviewed; series without F16 post-hoc)

- **Test.** RSS all-sky cloud liquid water over the ice-free ocean boxes of G24, Jul 2003–Jun 2024, four sensors.
- **Result** (% dec⁻¹, own records). F17 +1.0 ± 1.3 (S), −0.3 ± 1.5 (N); AMSR2 +1.5 ± 1.8, +0.9 ± 2.0; AMSR-E +4.5 ± 3.5,
  −0.4 ± 4.4; F16 +12.0 ± 2.2, +12.4 ± 1.6. "Sensor-dependent": F16 departs from F17 from 2016 (to +15 g m⁻² by 2023).
  No sensor shows a fall. Without F16 (post-hoc): +2.0 ± 0.9 (S), +0.3 ± 1.1 (N).
- **Limit.** F17 and AMSR2 drift against each other by 2.4–2.8 % dec⁻¹, more than the fall of 1.3 the southern water
  route would need.
- **With sections 12 and 13.** North: optical thinning with no loss of water is what a fall in droplet number gives
  (N_d −8.5 % dec⁻¹); pattern and timing unconfirmed. South: amount unchanged, water not falling, N_d change small;
  the liquid water budget predicts no darkening, CERES shows +0.63 per cloud. Two thirds of the southern trend is in
  mid- and high-topped cloud (G10), which none of these measurements describes.

## 15. The darkening is the same in the Terra and Aqua CERES instruments, and MISR confirms that it happened but fixes its size only to within a factor of about two — existence and pattern supported, size unverified (G16, G27–G31 pre-registered, reviewed; anchors and half-periods post-hoc)

- **One instrument at a time (to Dec 2019).** All-sky reflected SW at 40–60°: Terra −0.66, Aqua −0.59 (S); −0.57, −0.68
  (N) W m⁻² dec⁻¹; differences +0.07 ± 0.12 and −0.11 ± 0.08; both agree with EBAF on the same cells (G27).
- **When.** Over the ocean (60° S–60° N) CERES albedo changed by +0.30 ± 0.80 % dec⁻¹ in Jul 2003–Jun 2011 and
  −1.88 ± 0.75 in Jul 2011–Dec 2019. The darkening is a feature of the second half (G29 review).
- **MISR, relative.** MISR falls against CERES by 0.40 ± 0.16 % dec⁻¹ over ocean, 0.69 over land, 0.95 ± 0.34 at six
  desert calibration sites (G27, G28); at deep convective clouds by 1.0 [0.8, 1.2], and MODIS against CERES by 0.4–0.5
  (G31). These relative drifts are as large as the darkening (0.7–0.8).
- **MISR, absolute.** MISR's own drift is not constant (fast before 2011, slower after) and must be taken from a
  target assumed invariant. With 593 desert cells the near-infrared drift is −1.17 ± 0.25 (2003–2019). The fraction
  of the CERES ocean darkening that MISR's near-infrared band then confirms:

  | MISR drift taken from | 2003–2019 | 2011–2019 |
  |---|---|---|
  | deserts | 0.40 ± 0.30 | 0.75 ± 0.31 |
  | deserts, allowing the darkening CERES sees there in clear sky | 0.88 ± 0.38 | 1.23 ± 0.41 |
  | deep convective clouds, MODIS optical depth held fixed | 0.86 ± 0.30 | 0.54 ± 0.25 |
  | deep convective clouds, no optical depth | 0.46 ± 0.37 | 0.48 ± 0.39 |

  By the registered rules G30 "does not discriminate" and G31 has no reading; the G29 verdict ("CERES darkens faster
  than the blue band supports") is recorded and its reading withdrawn, because it assumed a constant drift.
- **Meaning.** An independently calibrated imager shows the ocean darkening after 2011. It supports between about
  half and all of the CERES size; it cannot do better, because deserts and deep convective clouds are not invariant
  to better than about 0.5 % dec⁻¹ and move against each other by about 1 % dec⁻¹ between the halves of the record.
  In 2011–2019 CERES darkens at both kinds of target (−1.19 ± 0.67 and −0.70 [−1.36, −0.38]); whether the targets
  changed or CERES drifted is not decided. Ocean heat content is the only other outside bound (section 4, G1d).
- **Longwave (G27).** Kernel-corrected longwave cloud trend: +0.00 ± 0.20 (S), −0.18 ± 0.20 (N), −0.33 ± 0.19 (tropics,
  control); predicted from month-to-month variability −0.11, −0.23, −0.22. "Undetermined" in both bands.
- **Clear-sky dependence (G27).** To 2019 the southern cloud-effect trend is +0.16 with observed clear footprints and
  +0.39 with EBAF's total-region clear sky on the same cells; the all-sky trend is unaffected.

- **Trend intervals audited (G47; reviewed 2026-11-24).** The `linear_trend` 95 % interval covers 0.93–0.95 for pure AR(1)
  residuals with φ ≤ 0.6 (0.84–0.86 for AR(1) plus white noise at φ 0.8), and 0.74–0.87 for residuals with longer memory
  (tropical and 60° S–60° N sensor differences; the lower end with AR(3)-AR(12) noise fitted to the sample, from the review);
  the annual-mean method is not calibrated there either (0.84–0.90). Re-deriving the intervals of the
  section 15 MISR/CERES trends with the annual-mean method changes half-widths by 0.7–1.7× and flips only one component
  (second-half MISR near-infrared); the 0.5-threshold verdict does not change. Step intervals are by-year bootstraps and
  are not covered by this audit. Registered verdict on `linear_trend`: "under-covers" (3 of 6 fitted-memory cells). The
  audit was reviewed on 2026-11-24 (analysis_plan, G47 review). The G45 and G46 water trends are in section 21.

## 16. The southern darkening is concentrated after 2015–2016, and a controlling-factor model trained before it predicts the opposite sign after it — model failure supported; a shift is not distinguishable from trend plus red noise (G69); cause open (G32 pre-registered, reviewed; robustness post-hoc)

- **Shape.** 40–60° S, all-cloud SW cloud effect, anomalies against 2003–2015 (W m⁻²): within ± 0.5 to 2014, then
  +0.49 (2015), +1.10, +0.25, +0.85, +1.36, +1.82, +0.10, +1.06, +1.04 (2023). Window means: +0.82 [+0.17, +1.47] for
  2017–2019 and +1.01 [+0.30, +1.72] for 2020–2023. A selection-aware test (G69: break month and belt chosen, trend +
  AR(1) null) cannot tell this shape from a linear trend plus red noise (p = 0.52 for 40-60° S alone, 0.998 with the belt
  choice; under half the power to tell them apart), so "shift" here is descriptive.
- **Out of sample.** The ridge model of sea-surface temperature, stability, advection, humidity, subsidence and wind,
  trained on 2003–2015 (12-month skill r 0.58), predicts −0.22 [−0.56, +0.02] and −0.74 [−1.27, −0.22] for those
  windows from the observed predictors: "does not reproduce" in both. The same holds with training to 2012, without
  the stability term (−0.09, −0.05), and with the model fitted to the whole record (−0.10, −0.60).
- **Not the flux conversion.** For overcast low liquid cloud at fixed viewing geometry (Aqua, 3.4 M footprints) the
  flux trend is in the radiance; the radiance-to-flux conversion has no trend (−0.06 [−0.15, +0.04] % dec⁻¹) and no step
  at the change of cloud input in March 2016 (−0.10 % [−0.26, +0.06]).
- **Meaning.** The Southern Ocean warmed abruptly in 2016, but through the local cloud controls that warming does not
  produce the darkening. Whatever lowered the reflectance of southern mid-latitude cloud from 2015–2016 acts at fixed
  cloud amount and outside the controlling factors; liquid water and droplet number explain at most a part (sections
  12–14, 18).
- **Limits.** Three or four yearly values per window; the footprint test covers overcast low liquid cloud only; the
  northern band has no detectable shift in 2017–2019 and one of +0.99 in 2020–2023 (predicted −0.21).

## 17. The southern change in detail: the pattern is weather that the controlling factors predict; the mean is in no measured cloud property — supported (G34–G39 pre-registered, reviewed; several controls post-hoc)

- **Pattern.** At 45–55° S the darkening by longitude sector and season (2017–2023 against 2003–2014) is reproduced
  in pattern by the controlling-factor model trained to 2015 or to 2012 (r 0.57 with the ice-loss pattern, 42 % of
  the across-unit variance), mainly through where the ocean warmed (G38). The link to the Antarctic sea-ice retreat
  (r 0.635, combined null p 0.0035; G34) is a common pattern of ocean warming and ice loss, not a route through the
  ice; it is not there with a 2009–2014 or 2010–2014 base (r 0.09, −0.11) and does not run through droplets (G37).
- **Mean.** After the prediction a residual of +1.1 to +2.5 W m⁻² stays in every sector (mean +1.72; all-sky −1.03,
  clear-sky +0.35 to +0.50). The space lidar sees no change of opaque-cloud fraction (+0.001 ± 0.005 night, −0.002 ±
  0.007 day), cloud cover, height or phase at the shift, and would have seen one three to four times smaller than
  the CERES step needs (G36). No microwave sensor shows a fall in liquid water, and a fall of the size the water route needs is not excluded (section 14); the clouds did not become more uneven (G34).
- **Independent instruments at the shift (G35).** MISR's raw record drops year by year with CERES (2018: −1.25 against
  −0.99 %); after its drift is removed the confirmed fraction is 0.57 [−0.08, 1.05]: "does not discriminate". VIIRS
  and Aqua agree on a droplet-number step of −3 % (2.1 µm) or −1 % (3.7 µm).
- **Shift statistic (G33; reviewed, no defect).** Annual means, 2016–2023 minus 2004–2015: +0.82 W m⁻² (S, from 2015), +0.52
  (N, from 2018); reached at any split in 1.9 % and 0.8 % of 20-year control windows of 21 models; 2 and 5 of 47
  forced runs; both bands together in none. The shares do not rest on the most variable models (1.1 % and 0.3 %
  without the two most variable) or on overlapping windows; two-sided 3.4 % and 1.5 %.

## 18. Clouds did not retreat: from 60° S to 60° N CERES albedo falls with no loss of cloud cover, opaque cloud, height or liquid phase in the lidar (2007–2022); droplet loss covers part; the size and cause of the rest are open, and the joint budget (section 21) cannot isolate a remainder — supported for the lidar part (G40–G42 pre-registered, reviewed; several variants post-hoc)

- **Lidar closure, whole record (G42).** Ocean, 2017–2022 against 2007–2014, in 10⁻³ of albedo. At 60° S–60° N CERES
  albedo falls by −3.05 ± 0.83 while the lidar's opaque-column fraction rises (+6.1 ± 3.7 ×10⁻³) and its cloud cover
  does not fall (+4.2 ± 5.4). "Opaque cloud does not account for the darkening" in all five wide bands, including
  both northern ones (20–40° N: Δα −6.94 ± 1.54, opaque fraction −4.8 ± 4.1; 40–60° N: −6.22 ± 2.39, +2.3 ± 6.0), and in
  8 of 12 ten-degree belts (3 have no darkening to account for, 1 is undetermined; the registered prior of 9 was
  not met). No band shows a loss of liquid phase; the share of cloud at 3–7 km falls slightly (−3.7 ± 2.8 ×10⁻³).
- **Regional variability (G40).** The opaque fraction co-varies with CERES albedo across sectors and seasons in every
  belt (r 0.42–0.88, one slope before and after 2016): CERES's regional variability is confirmed by the lidar.
- **Size of the unexplained part.** U = albedo change beyond what opaque cloud explains: −4.58 ± 1.03 at 60° S–60° N
  (−1.98 ± 0.45 % of albedo per decade); −3.23 ± 0.88 with the after-window 2017–2018 (before the lidar's own changes
  of 2019–2021, which the registered flag caught); −3.44 ± 0.89 with cloud cover in place of the opaque fraction;
  −0.84 ± 0.76 if the lidar's whole 2007–2014 rise is treated as artefact (an upper bound on lidar drift; then only
  the two northern bands keep a clear U). Negative in every variant but that one; size uncertain by a factor of
  several. The opaque fraction does not creep upward by itself: it is flat over desert cells, and it rises in two
  steps (2009→2010, 2019→2020) together with total cloud cover.
- **Timing.** By the registered rule the unexplained part is "steady" (−5.1 ± 1.6 per decade in 2007–2014, −5.4 ± 1.3
  in 2015–2022), but 2007 and the 2009→2010 lidar step carry much of the first half (−3.4 ± 1.6 for 2008–2014); from
  2010 its fall is the fall of CERES albedo. Not established as steady since 2007; not a step at 2016.
  These timing statements concern different quantities and are not reconciled by one analysis: section 15's
  half-period split is CERES ocean albedo at 60° S–60° N (second half of the record), section 16's shift is the
  40–60° S all-cloud cloud effect against 2003–2015 (from 2015–2016), and this one is the part of the albedo change that
  the lidar's opaque fraction does not explain.
- **Droplets (G41, G42).** Droplet number at 3.7 µm falls in every belt in Aqua, Terra and VIIRS (60° S–60° N: −4.8 ±
  1.7 %, −2.0 ± 0.8 %, −4.6 ± 2.1 %); at 2.1 µm Terra has the opposite sign. With the standard slope imposed this is
  0.24–0.58 of the unexplained part in 2010–2020 and leaves −2.96 ± 1.18 (−1.3 % per decade) at 60° S–60° N over
  2007–2022. Across units the albedo change does not follow the droplet change (fitted slope 0.006 [−0.011, 0.030]
  against 0.028–0.055). The Aqua series is not a steady decline (two drops, 2013–2015 and 2019–2020; the lowest
  years overlap Aqua's orbital drift, not checked).
- **Remainder.** In the lidar-only closure (G42) a part of the albedo decline has no counterpart in cloud amount,
  opacity, height, phase or droplet number. Once microwave water, the droplet term and a CERES calibration bound are
  budgeted together (section 21, G45) the remainder cannot be told from zero in any wide band under the registered
  treatment: the budget is mostly width, not agreement. Where it does close, a CERES calibration drift taken from the
  desert trend does much of the work (−2.4 of −3.0 at 40–60° S). Its size would be of the order of CERES against
  desert-anchored MISR (section 15) and of the residual ageing that Dewitte et al. (2019) inferred from CERES's own
  regional changes (−0.5 ± 0.11 % per decade, EBAF Ed4.0; an interpretation, not an independent measurement). The
  independent radiometer ScaRaB (section 22) measures a CERES Aqua ocean drift of −0.75 [−1.11, −0.39] % per decade at
  30° S–30° N, but −0.39 [−0.83, +0.04] for Terra + Aqua and +0.15 [−0.39, +0.69] at sun angles of 40° and above; it
  does not reach 40–60° S. Not a proof of drift: the lidar cannot see optical depth inside cloud that already blocks the
  laser.

## 19. CERES does not darken over the Antarctic plateau or Greenland by the size of the unexplained remainder; deserts darken by −0.7 % per decade with regional differences — suggestive against a common drift of that size, no formal verdict (G43 pre-registered, reviewed; reading post-hoc)

- **Targets**, 2017–2022 against 2007–2014, % of albedo per decade: East Antarctic plateau in December–January −0.17 ±
  0.46 (clear-sky +0.04 ± 0.36); Greenland interior in June–July +0.41 ± 0.74; deserts clear-sky −0.67 ± 0.29 (regions
  −0.33, −0.67, −1.42). The unexplained remainder of section 18 is −1.3 (after droplets) to −2.0.
- **No formal verdict.** The plateau's invariance check (sub-boxes within 1.0) gives 1.02; with the divisor I wrote
  in the registration by mistake (0.95 for 0.90) it would have passed. Neither is used.
- **What the numbers show.** The plateau excludes a common darkening beyond −0.64 % per decade (95 %); no sub-box
  reaches −1.28. The most common regional change (the statistic of Dewitte et al. 2019) is −0.8 % for all-sky ocean
  and +0.5 % for clear-sky ocean over the nine years: unequal, so that argument for an instrument change does not
  hold in Ed4.2.1.
- **Limits.** Not excluded: a common change up to about −0.6 % per decade, a change confined to the near-infrared
  (snow under-weights it; the desert value would fit), or a scene-dependent error. No target is invariant to better
  than about 0.5 % per decade (plateau: a smooth gradient of 1.2 with longitude; deserts: 1.1 between regions).

## 20. Cloud cover: no instrument sees a loss in the south; in the north all see one at 20–40° N; globally the share of cover in the darkening is between about zero (lidar, MODIS) and a half (CERES cloud products) — south supported, global share instrument-dependent (G44 pre-registered, reviewed; height classes post-hoc)

- **South (40–60° S, 20–40° S), 2017–2022 against 2007–2014, relative change of cover:** lidar +1.9 ± 1.3 and +2.3 ± 1.8 %,
  Aqua MODIS +0.2 ± 0.3 and +0.6 ± 0.9 %, EBAF cloud area −0.2 ± 0.2 and −0.1 ± 0.7 %. No loss of cover; the southern
  darkening is a dimming of cloud at unchanged cover.
- **North.** 20–40° N: every instrument shows a loss (Aqua −1.4 ± 0.7 %, lidar −2.4 ± 1.7 %), about a third of the
  darkening. 40–60° N: CERES's cloud product shows less low cloud (−2.2 ± 1.3 %) and more high cloud (+3.9 ± 1.8 %), and
  a cover loss explaining a third to a half; the lidar shows no loss (+0.3 ± 1.3 %).
- **AVHRR (G49, CLARA-A3, an instrument family outside the MODIS lineage; 2017–2020 against 2007–2014).** 40–60° N: no
  loss (+0.33 ± 0.46 %), siding with the lidar against CERES's cloud product, so the 40–60° N darkening is not a
  cover loss in two independent instruments. 20–40° N: not verifiable with AVHRR (day +1.95, night −2.82: orbit-mix
  artefact, registered flag); the loss there rests on MODIS and the lidar. South: no loss, a gain at 40–60° S
  (+1.25 ± 0.25 %), as the lidar.
- **60° S–60° N.** Lidar +0.9 ± 1.2 %, Aqua +0.1 ± 0.4 %, EBAF −0.5 ± 0.4 %, FBCT −0.6 ± 0.4 %. The imagers agree to 2019
  and separate in 2020–2022 (MODIS fractions rise during Terra's and Aqua's orbit drift; EBAF does not). Cover share
  of the albedo step: −0.07 (MODIS) to +0.31 (EBAF) to +0.47 (FBCT). An unexplained part stays in every case.

## 21. The joint budget of the albedo change closes everywhere, but mostly because the microwave water sensors disagree by more than the signal — no unexplained dimming isolated, none excluded (G45 pre-registered, reviewed; sensitivities post-hoc)

- **Result.** Residual of the CERES ocean albedo change after cloud amount, microwave water, droplet number and a CERES
  calibration bound (desert drift), in 10⁻³: 40–60° S +0.61 [−5.81, +6.96]; 20–40° S +0.76 [−2.22, +3.75];
  20° S–20° N −1.11 [−3.56, +1.34]; 20–40° N −1.72 [−4.89, +1.44]; 40–60° N +1.71 [−4.62, +8.02]; 60° S–60° N
  −0.43 [−3.40, +2.60]. All "closed" (23–27 of 27 combinations in four bands, 15 and 16 at 20° S–20° N and 20–40° N).
  The registered paper-level reading (a dimming that no cloud property explains is the size of the CERES
  calibration uncertainty) is not met.
- **Why it is uninformative.** The F17 − AMSR2 water trend (−2.8 % per decade at 40–60° S, −1.8 at 60° S–60° N) is
  entered as a systematic and supplies 75–83 % of the residual variance; at 40–60° S the budget cannot call a dimming
  at all. With it off, 60° S–60° N with no calibration term still keeps a dimming (−3.3…−0.6); with the desert or
  plateau bound it closes. If F17 is biased low, the same case keeps the dimming (unregistered sensitivity).
- **What carries the closure.** The calibration term (−2.4 of −3.0 at 40–60° S; −1.55 of −3.05 at 60° S–60° N), from a
  desert drift (−0.67 % per decade) that the plateau (−0.17 ± 0.46) does not support (section 19); it is not the ScaRaB
  result of section 22.
- **Which water sensor drifts (G46; arbitration not run, post-hoc table).** GMI (2014–) and WindSat (2007–2019) were added.
  The registered arbitration could not run: no candidate interval covers a no-drift difference at the assumed noise (0.83–0.93
  against 0.93 needed). Post-hoc, AMSR2 agrees with GMI in every band while F17 falls against GMI in all six (−3.2 ± 3.2 %
  per decade at 40–60° S, −1.8 ± 2.3 at 60° S–60° N), but F17 shows no loss against WindSat over 2007–2019 at 40–60° S
  (+0.4 ± 1.3) and WindSat is not tied to GMI (±4–5). F17 probably drifts after about 2014; the data do not decide it, so
  the G45 water uncertainty stands. The failed gate came from an assumed white-noise share that the real F17 − AMSR2
  residuals do not show at 40–60° S (they are AR(1)); at 60° S–60° N the memory is longer than AR(1), where the lag-1 trend
  intervals used in G42/G45/G16-family trends could be too narrow. The audit of those intervals was done in G47 (section
  15; reviewed 2026-11-24). With the annual-mean interval the F17 − AMSR2 trend at 60° S–60° N (−1.79 ± 1.44 →
  ± 1.87) and the F17 − GMI trend there (−1.78 ± 1.07 → ± 2.25) contain zero, which weakens the water systematic at
  60° S–60° N; at 40–60° S it does not flip (−2.77 ± 1.38 → ± 1.28). G42's U is not covered.
- **Consequence for the paper.** Do not claim an unexplained cloud dimming. What stands: no loss of cloud cover, opacity,
  height or liquid in the south (sections 18, 20); a droplet loss that explains part; the remainder open between a
  CERES calibration drift and a cloud property the sensors cannot see. An independent radiometric anchor was then
  attempted with ScaRaB (section 22, G48–G51): it covers 30° S–30° N only, so the calibration term at 40–60° S is still
  assumed, not measured. A decisive step needs a water record whose trend is not in doubt or a measured calibration
  relation at southern sun angles.

## 22. CERES against the independent ScaRaB-3 radiometer, 30° S–30° N: matched hour by hour, CERES Aqua's ocean albedo falls 0.75 [0.39, 1.11] % per decade against ScaRaB; Terra and the Terra + Aqua combination are not distinguishable from zero after sun-angle correction; no drift over land (G48, G50, G51 pre-registered; G48-P, G50-P post-hoc; all reviewed)

- **G48 (CERES SYN monthly-hourly means against ScaRaB):** registered "undetermined" (+24.1 % per decade, driven by
  134 non-physical ScaRaB orbits in 2021 that the product does not flag); post-hoc with them removed −0.70
  [−1.85, +0.45], too noisy to decide.
- **G50 (each CERES instrument against ScaRaB, same day, hour and 1° cell, 2012–2020, ocean):** registered verdict
  "consistent with a CERES drift of the G45 size", T = −0.63 [−1.21, −0.06] % per decade (Aqua −0.87, Terra −0.51);
  every guard passed and an independent review reproduced every number. No step at CERES production-code changes or
  at ScaRaB's processing changes.
- **But it does not survive the sun-angle correction for the combination (G50-P, post-hoc).** The paired observations
  drift apart by up to ±2 min within the hour after 2017; comparing albedos instead of fluxes gives Terra + Aqua −0.39
  [−0.83, +0.04] (undetermined), **Aqua −0.75 [−1.11, −0.39]**, Terra −0.31 [−0.77, +0.16], land +0.26 [−0.16, +0.67];
  ocean minus land −0.65 [−0.93, −0.37]. No dependence on scene brightness is shown (an apparent one was a selection
  artefact).
- **Radiance level (G51, geometry-matched footprint pairs; registered "undetermined").** Aqua ocean radiance −1.25
  [−4.34, +1.85] % per decade, flux minus radiance +1.54 [−1.46, +4.54]; Terra + Aqua radiance −1.93 [−4.16, +0.30],
  difference +1.17 [−0.25, +2.60]; land −0.30 [−1.42, +0.81]. Too few same-geometry pairs to decide; the point
  estimates put the ocean decline in the radiances rather than in the flux conversion (not significant).
- **Consequence for the paper.** ScaRaB reaches 30° S–30° N only; the south is reached by extrapolation. A drift of the
  needed size is present in Aqua's ocean fluxes and absent over land, which makes it an ocean-specific CERES–ScaRaB
  difference (flux conversion over ocean on either side, or an Aqua effect; CERES's own conversion has no trend for
  overcast low liquid cloud, section 16), not a uniform gain loss. For the Terra + Aqua record that EBAF uses it is not
  established (−0.39 [−0.83, +0.04]), and in the sun-angle class that matters for the south (≥ 40°) it is +0.15
  [−0.39, +0.69] against −0.55 [−0.88, −0.22] below 40°. Terra and Aqua show the same 40–60° S darkening (section 15), so
  an Aqua-only drift is not shown to account for it. The transfer of the uniform −0.63 to 40–60° S (G50-P item 3, post-hoc: G45's
  calibration term −2.4 × 10⁻³ replaced by −2.27) is not supported once the sun-angle correction is
  applied. No transfer by satellite and sun angle has been computed or registered. The south therefore stays open
  between a CERES ocean error of unmeasured size at southern sun angles and a cloud property no sensor sees.

## Withdrawn

- "Most of the darkening is cloud brightness at fixed type, i.e. a physical change" and the related "contradiction of
  Ceppi et al. 2026's amount-dominated picture". The brightness term is mostly a MODIS τ-classification artefact (MISR,
  section 4). Later tests find no loss of cloud cover at 40-60° S in lidar, MODIS, CERES or AVHRR (sections 18, 20), so the
  change is not mainly in cloud amount either; what changed at fixed cover is open (section 21).
- "MISR sees drifts in both MODIS and CERES" and "CERES carries 0.43–0.56 of the dimming" (2026-10-31, same day:
  mechanical M1, then mixed radiance/reflectance units).
- "Calibration residual on both satellites" (P1-F) — not robust on Aqua with seasonal effects.
- "Much of the camp disagreement comes from one Aqua MODIS band" — refuted by P1-G.
- "NOAA-20 FM6 has a SW response loss" — VIIRS bands dim with CERES; not FM6-specific.
- Aqua DCC 0.858-µm trends — saturation artefact (review finding).
- The G2 "Mixed, CERES weight 0.57" branch — superseded by the unit-consistent branch M (section 4c).
- The "Aqua 2.13 µm drift" explanation of the Aqua–Terra N_d gap — the Aqua decline is confirmed by VIIRS (section 6); the gap
  is unexplained.
- The G29 reading ("CERES darkens faster than the blue band supports") — assumed a constant MISR drift (section 15); the
  verdict as registered is recorded.
- The G20 sensitivity that excludes the 7 models failing the insolation check — not pre-registered, withdrawn as evidence
  (section 9).
- G50's registered verdict "consistent with a CERES drift of the G45 size" for the Terra + Aqua combination — does not
  survive the sun-angle correction (G50-P); it stands for Aqua (section 22).

## Open items

- **SH mid-latitude darkening (40–60° S, all cloud levels)** that meteorology cannot explain (section 7).
  - Excluded so far:
    - domain size and SAM (G8);
    - storm track, MCAO, sea ice, sea salt and dust (G9);
    - land and the NOAA-20 merge (G9 T7/T8).
  - Also excluded: chlorophyll (DMS proxy), OM and BC smoke AOD (G15).
  - On the all-cloud target, in both hemispheres (G17d), the same controls are excluded. The NH 40–60° band has the same
    sign failure (section 8).
  - MISR confirms the CERES albedo-trend pattern, including within 40–60° S (r = 0.66, G16). A CERES error common to all
    scenes is not tested by that pattern.
  - G20–G22: CMIP6 models simulate no forced darkening in either band and the observation is in the upper tail
    (section 9); the pattern is a mixture of displacement and weakening in place, which a regime-area term cannot
    separate (section 10). G23 (section 11): the southern residual exceeds every model's reconstruction error
    (bias-corrected 0.856); the northern one (0.614) is not separable from the method's error. G20 now covers 47 models.
  - This is the largest piece of the darkening that meteorology does not reproduce in the CERES record. Whether it is a
    cloud change that no sensor sees or a CERES ocean error is unresolved (sections 21, 22); no unexplained dimming is
    isolated.
- EarthCARE vs CERES FM6 (G1f, 2026-11-04): not informative. The two coincide only near 29° S, where DCC are rare
  (3 pairs).
- The CERES-vs-in-situ λ tension (0.63 vs 1.30), not explained by the scene-dependent error under branch M.
- The physical mechanism of the NH-weighted part (G1i lead; IMO2020 corridors show a real but small fixed-τ aerosol
  effect).
- The Terra-vs-Aqua N_d gap. NOAA-20 VIIRS N_d is used in the G4 E2 corridor check and in G87's check of Aqua's post-2022 drift (section on G87); the
  P1-G continuity script stores no NOAA-20 entry.
- The Stage 0c excess over Ceppi et al.'s 0.22 (0.02–0.04): about half is explained post hoc (2026-11-28,
  `outputs/stage0/swcre_low_posthoc_0c.json`) if S̄/S uses the 60° S–60° N area-mean insolation (0.240) instead of per-cell
  insolation (0.259); merging NOAA-20 after the normalisation changes nothing (0.259). The rest is unexplained.
- Which microwave water sensor drifts (F17 against AMSR2/GMI/WindSat; section 21, G46): undecided; it sets the water
  systematic of the joint budget.
- The CERES ocean calibration at southern sun angles: ScaRaB covers 30° S–30° N and gives Aqua −0.75, Terra + Aqua −0.39
  [−0.83, +0.04], ≥ 40° sun angle +0.15 [−0.39, +0.69] (section 22); the radiance-versus-flux split (G51) is undetermined.
- The 2009→2010 lidar step and the lidar's own drift (section 18).
- Aqua orbital drift in the droplet-number series (section 18; not checked).

