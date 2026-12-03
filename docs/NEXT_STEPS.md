# Next steps: from here to the first GPU test

**Where things stand (2026-11-19).** `main` is green, the Godot Vulkan smoke test included. The Track B shaders are
fixed and their compute passes tested on lavapipe. Phases 1–3 are done, and four GPU sessions (Phase 4) have run on
Tier 2 hardware: their findings are under Phase 5, which is in progress. Gates 0 and 1 pass. Gate 2 doesn't yet:
since 2026-11-28 Lumina beats SDFGI in both of its scenes, but Sponza and volumetrics are over the Tier 2 time
budget. Track B waits on a custom Godot build, decided below.

**Target engine: Godot 4.7.2**, the current stable release. The reasons are in "Godot 4.5 → 4.8" below.

How it runs:

- Phases 1–3 happen remotely: in the cloud, plus CI on lavapipe (Mesa's CPU Vulkan driver).
- Phase 4 is one sitting at a GPU machine.
- Work lands through pull requests whose CI must be green before merging. Everything goes through one working
  branch, so consecutive phases sometimes share a PR.

## Phase 1: move to Godot 4.7 (remote) — done (#3)

1. Move the `thirdparty/godot-cpp` submodule from the 4.4 branch to `10.0.0-stable`. Build against
   `api_version=4.7` in SCons and `GODOTCPP_API_VERSION=4.7` in CMake.
2. Fix whatever v10 breaks, keeping zero warnings in our code.
3. Set `compatibility_minimum = "4.7"` in `prism_rp.gdextension`. Move the CI and release workflows, README and QA
   scripts to Godot 4.7.2.
4. Point the tests that read Godot's API dump (the GDScript API-name check) at the 4.7 file.

**Done when:** every CI job is green on Godot 4.7.2, the Vulkan smoke test shows no new validation findings against
its baseline, and the lavapipe suites pass.

**Risks:** the size of the v10 migration is unknown until it builds. Godot 4.6 reportedly changed motion vectors,
which Chronos depends on; Phase 3 adds a lavapipe check and Phase 4 confirms it on a GPU.

## Phase 2: Chronos for 4.7, HDR-aware output (remote) — done (#3)

Godot 4.7 can drive HDR displays, but Chronos's SDR look clamps to [0, 1] and would throw HDR away.

1. Each frame, the main thread reads whether the window outputs HDR and its `get_output_max_linear_value()`. The
   render thread uses that copy, the same way Chronos already handles its other settings.
2. With HDR output on, the SDR look maps highlights up to that maximum instead of 1.0. With it off, output stays
   bit-identical to today's.
3. Retire the placeholder `output_display_mode` values (Display P3, HDR10) in favour of Godot's own HDR output. Old
   scenes get a warning and a mapping, and the README's HDR section is rewritten.
4. Add lavapipe tests of the tone mapping at maximum linear values 1.0 (unchanged) and 4.0 (midtones unchanged,
   highlights extended).

**Done when:** the new and existing Chronos tests pass and CI is green.

## Phase 3: a one-command GPU session (remote) — done (#4)

1. **`tests/gpu_session.py`.** It:
   - checks for a Vulkan GPU and Godot 4.7.2, downloading Godot if it's missing;
   - builds the extension, links (or copies) the addon and imports the project;
   - runs `run_gpu_validation.py` (every scene and configuration, plus Gate 1), and Gate 2 if Blender is installed;
   - packs report, images and logs into one zip and prints its path.

   It works on Linux and Windows.
2. **New validation configurations:**
   - alpha-hashed foliage in scene 02 (Godot's alpha-hash transparency resolved by Chronos);
   - translucency ghosting in scene 05 (opaque capture feeding the reactive mask);
   - an HDR on/off pair, run when the display supports HDR.
3. **Motion-vector check on 4.7:** a CI capture on lavapipe of a known camera move, checking the sign and size of
   Godot's motion vectors as Chronos reads them. This catches a convention change before the GPU session.
4. **A CI job running `gpu_session.py --software` on lavapipe,** so the session script itself is tested on every PR
   and doesn't fail on your machine.
5. **`docs/GPU_TEST_PLAN.md` refreshed:** `main` instead of the old branch, Godot 4.7.2, the new checks, and how
   to run it.

**Done when:** CI runs the whole session end to end on lavapipe and uploads the zip.

## Phase 4: the GPU session (about an hour at a GPU machine) — first run done

First run (Linux, Tier 2, X11):

- **Vulkan validation:** nothing from Prism RP. Every message also occurred in the `baseline_godot` runs.
- **Motion vectors:** 0.037 px median error for about 11 px of motion (0.035 px with jitter).
- **Timings, all within budget:** Chronos 0.25–0.40 ms (0.79 ms with alpha-hashed foliage), optics about 0.04 ms,
  Lumina 0.5–1.7 ms (2.1 ms in one debug view).
- **Gate 1:** 4 of 5 scenes pass (mean FLIP 0.019–0.047). Scene 05 failed at 0.158 because its sparks were unseeded
  and differed between the reference and test captures.
- **Not run:** Gate 2 (the installed Blender was 3.0, too old) and HDR (an X11 session).

On the GPU machine: `git pull`, then `python3 tests/gpu_session.py --tier <tier1|tier2|tier3>`. It writes one zip with
the report, images and logs (details in `GPU_TEST_PLAN.md`).

What gets judged (from `ROADMAP.md`):

| Check | Pass |
| :--- | :--- |
| Vulkan validation | No errors that Prism RP introduces |
| Gate 1 (Chronos) | FLIP < 0.08 at 50% render scale against the supersampled reference; Chronos < 1.65 ms on Tier 2 |
| Gate 2 (Lumina) | As revised below and in `ROADMAP.md`: beats SDFGI against the Cycles reference (needs Blender), above the interim floor, settles within 6 frames, GI + SVGF < 2.40 ms on Tier 2 |
| By eye (`GPU_TEST_PLAN.md`) | No particle ghosting, foliage shimmer under control, motion vectors right, HDR highlights correct on an HDR display |

**Optional extras:** an HDR display for the HDR check (on Linux it also needs a Wayland session), and Blender 4.x or
5.x for Gate 2.

## Phase 5: after the session (remote)

1. Fix what the session finds. Where possible, each finding becomes a failing test first, then a fix. From the first
   run:
   - **Bloom streaks:** Chronos' FFT bloom drew starburst spikes across the whole frame, wrapping around its edges.
     The spikes are now finite strips in frequency space (lavapipe tests for locality, positivity and visible spikes).
   - **Scene 05:** the sparks use a fixed seed, so Gate 1 compares the same particles.
   - **Lumina is diffuse only:** with SDFGI off, metals reflected nothing. The rig turns on screen-space reflections
     when Lumina runs (not for Gate 2), and the README says so.
   - **Session script:** an old Blender gets a clear skip instead of a traceback, and validation counts only errors
     that stock Godot doesn't also produce.

   The second run (Blender 5.3) confirmed all of these and scored Gate 2 for the first time: 14.2 dB fitted in the
   Cornell box and 21.4 dB in Sponza, against 36.

### Gate 2, revised

36 dB of PSNR against a path tracer means an average error of about 1.6% of full brightness everywhere in the frame.
Screen-space GI can't get there: it never sees light from surfaces off screen or hidden behind others, and it is
blurrier than per-pixel path tracing. What this project needs from Lumina is to look clearly better than stock
Godot's GI, without artifacts and within budget, so Gate 2 now asks for that (`ROADMAP.md`):

- **Beat SDFGI** against the same Cycles reference, measured the same way, on every Gate 2 scene.
- **Above an interim floor** of fitted PSNR (below), with a higher target for the ray-query fallback, still to be re-derived (`ROADMAP.md`).
- **No visible artifacts** in the test plan's Lumina checks.
- **Settle within 6 frames** after a light switches on (`tests/check_gi_convergence.py`).
- **GI + SVGF under 2.40 ms** on Tier 2 (0.5–1.7 ms on the first run).

Gate 2 compares the bounce light of the scene's lights with emission off: the Cornell box's ceiling panel is drawn next
to the point light that actually lights it, and counting its light as Lumina's would light the box twice. CI measures
all of this on lavapipe (report only) and renders the reference twice to bound the best possible score.

What the first fair comparison shows Lumina needs, in order: no dark band where screen-space rays leave the screen
(edges and the floor near the camera), much weaker colour bleeding next to bright, saturated lights (red and blue
smears on Sponza's columns), and no bright blobs from individual probes.

**First measurement (CI, lavapipe, 128 samples, emission off):**

| Scene | Lumina, fitted (centre) | SDFGI, fitted (centre) | Best possible (reference noise) |
| :--- | :--- | :--- | :--- |
| Cornell box | 13.5 dB (11.5) | 16.6 dB (14.6), 6.6x too dark before the fit | 27.7 dB |
| Sponza | 22.4 dB (23.8) | 27.3 dB (26.0) | 36.1 dB |

Settling: 37% away from the settled result after 6 frames, not settled after 12 (needs under 10% by 6).

So Lumina doesn't pass the revised Gate 2 yet: SDFGI is ahead by 3 dB in the Cornell box and 5 dB in Sponza, and
Lumina settles far too slowly. The Cornell reference is noisy enough at 128 samples that nothing can score above about
28 dB (about 34 dB at 512): the old 36 dB was out of reach there whatever the GI.

**Interim floor: 22 dB fitted** on every Gate 2 scene since Gate 2 measures multi-bounce light (below); 25 dB from #22 and 20 dB before that. Beating SDFGI is the real bar; the floor catches output that
is badly wrong in a scene where SDFGI also does poorly (it sits above SDFGI's Cornell score, below Lumina's Sponza
score and well below the reference's noise ceiling).

**Next for Lumina, in order:** settle within 6 frames (react to lighting changes instead of averaging over many
frames); no dark band where screen-space rays leave the screen; much weaker colour bleeding next to bright,
saturated lights; no bright blobs from individual probes. CI's Gate 2 and settling numbers measure each step.

**Third GPU session (Tier 2, after #8–#10, 512 samples):** every stage ran. Gate 1 5/5, no validation errors
caused by Prism RP, Lumina settles after 1 frame (5% at 6 frames). The release exports load and run Prism RP on
Linux and, through Wine, on Windows (Chronos 0.15 ms, Lumina 0.6–0.7 ms at 1280x720).

| Scene | Lumina, fitted (centre) | SDFGI, fitted (centre) | Lumina's mean vs the reference |
| :--- | :--- | :--- | :--- |
| Cornell box | 15.2 dB (13.3) | 17.3 dB (15.6) | 0.50x |
| Sponza | 21.8 dB (23.4) | 30.1 dB (28.8), 2.8x too bright before the fit | 0.38x |

Lumina was too dark, not misplaced: 87% (Cornell) and 96% (Sponza) of its squared error is where it is darker than
the reference, mostly on walls and floor near the camera. Each interval's length in screen pixels was turned into a
world length at the probe's own depth, so a probe could see about as far as it was from the camera (four levels,
8 px spacing, 1080p): the near floor and the walls beside the camera never reached the lit far side of the room.
Intervals are now measured in pixels along the ray's projection on screen, and the top level runs on until the
ray leaves the screen. A lavapipe test (a corridor whose far half is lit) gets 1.07x the analytically integrated
light on the near wall, against 0.007x before.

**Fourth GPU session (Tier 2, after #11, 512 samples):** every stage ran again. Gate 1 5/5, no validation errors
caused by Prism RP, Lumina within 10% of its settled light on the first frame (2% at 6 frames), motion vectors 0.037 px
off, and the release exports run on Linux and on Windows through Wine.

| Scene | Lumina, fitted (centre) | SDFGI, fitted (centre) | Lumina's mean vs the reference | Lumina before #11 |
| :--- | :--- | :--- | :--- | :--- |
| Cornell box | 20.05 dB (17.9) | 17.3 dB (15.6) | 0.79x | 15.2 dB, 0.50x |
| Sponza | 25.2 dB (25.3) | 30.1 dB (28.8), 2.8x too bright before the fit | 0.97x | 21.8 dB, 0.38x |

The Cornell box now passes Gate 2's image checks, by 0.05 dB over the floor. Sponza doesn't: SDFGI is 4.9 dB ahead
on the GPU (8.3 dB before #11). On lavapipe the gap is only 2.1 dB because SDFGI scores 2.8 dB lower there, while
Lumina scores the same on both (25.2 dB), so the GPU numbers are the ones to beat.

What changed, and what's left:

- **Near the camera:** measured the same way on both sessions (after the brightness fit), the share of Lumina's
  squared error where it is darker than the reference fell from 85% to 61% (Cornell) and from 90% to 75% (Sponza).
  In the validation screenshots the Cornell box's near floor is now nearly as bright as stock Godot's, and so is
  Sponza's near left wall. Still too dark: surfaces whose light comes from off
  screen or behind the camera, such as the camera-facing side of the Cornell box's small block (about half as bright
  as with SDFGI), the Sponza pillar face along the right edge of the frame and the undersides of Sponza's upper
  gallery. The ray-query fallback is the fix for light that was never on screen.
- **Colour:** 16% of Lumina's Sponza error is in colour rather than brightness (12% before). The red and blue smears
  on Sponza's columns are now its most visible artifact.
- **Blobs:** bright, round probe blobs are back in the Cornell box. Before #11 a few faint ones sat on the ceiling;
  now there is a strong one on the right wall, a fainter one beside it and one on the ceiling.
- **Thin geometry (scene 03):** the louvre slats and upper wire grid are still black with Lumina, so the short reach
  wasn't the cause. Black turns out to be nearly right (below).
- **Translucency (scene 05):** with Lumina, the red and green translucent panes come out grey; with SDFGI they're
  tinted. Not investigated yet.
- **Cost:** Lumina takes 1.1–1.8 ms in each scene's default view, 1.3–2.0 ms in the full pipeline and at most 2.3 ms
  in a debug view, all under the 2.40 ms budget. Foliage takes 1.67 ms (2.02 ms in the full pipeline). Last session's
  2.40–2.42 ms foliage frames had a running average of 2.20–2.23 ms. The budget check reads a single frame, and in
  these two sessions a single frame sat up to 0.66 ms above or 0.40 ms below the running average. Running the top
  level's rays until they leave the screen added about 0.1 ms to the trace pass.

**The Gate 2 reference rendered Godot's colours undecoded (fixed in #13).** Godot treats every authored colour
(albedo, emission, light, ambient and background colours) as sRGB and decodes it to linear before lighting. The scene
export handed Blender the authored numbers, which Blender reads as linear, so the reference's surfaces were brighter
and less saturated than the ones Godot draws: a 0.5 grey reflected 50% of the light instead of 21%, and a saturated
red (0.8, 0.1, 0.1) bounced 8 parts red to 1 green instead of 60 to 1. The ambient and background were too bright in
the same way. Every Gate 2 number above was measured against that reference, SDFGI's as much as Lumina's. The export
now writes colours as authored with their energies kept separate, `godot_to_blender.py` decodes them the way Godot
does, and a reference test renders an authored 0.5 background and ambient and expects 0.214.

Gate 2 against the corrected reference (same build as the fourth session, Tier 2, 512 samples):

| Scene | Lumina, fitted (centre) | SDFGI, fitted (centre) | Lumina's mean vs the reference |
| :--- | :--- | :--- | :--- |
| Cornell box | 21.5 dB (19.3) | 18.7 dB (16.9) | 1.07x |
| Sponza | 32.4 dB (32.5) | 34.2 dB (33.6), 6.7x too bright before the fit | 2.36x |

The Cornell box passes Gate 2's image checks, 1.5 dB over the floor and 2.9 dB ahead of SDFGI. In Sponza SDFGI leads
by 1.7 dB, not 4.9. Colour is now a larger share of Lumina's Sponza error (28%, up from 16%), so the smears on the
columns are real and are the next Lumina fix.

**Thin geometry (scene 03) isn't a Lumina bug.** A Cycles render of scene 03 with its real materials (copper and steel,
metallic 1.0, roughness 0.06–0.10) shows the slats and wires nearly black: they're smooth metals reflecting a dark
sky, and the sun lights only their backs. Lumina's wires match that render and its slats are a little too dark, while
SDFGI makes the slats 85 times too bright. What Lumina misses on the slats is a faint copper reflection, because it has
no specular term for metals. That needs each metal's real colour, which stock Godot doesn't give a compositor effect
(`needs_separate_specular` does give it the metallic value), so it belongs with the custom build's real albedo.

**The reference's lights didn't match Godot's either (fixed in #14).** A white floor under one light, rendered by both
Godot 4.7.2 and the reference, showed two differences. Godot multiplies a directional light's energy by pi and divides
its Lambert term by pi, so a sun of energy 1 shows 1.0 on a white surface facing it; the reference's sun showed 1/pi.
And Godot's lamps fade as `max(1 - (d / range)^4, 0)^2 * d^-attenuation`, where Blender's fade with the inverse square: with
Godot's default attenuation of 1 and a long range, a surface 2 m from a lamp gets twice the inverse square's light. The reference's sun is now pi times stronger, and each lamp scales its
emission by the distance to the lit point so it fades exactly as Godot's does (within 0.1% from 1.0 to 1.8 m). Two
reference tests hold both to Godot's numbers. The brightness fit couldn't have hidden this: it removes one overall
factor, and Sponza's sun was off against its lamps.

Gate 2 against the reference with both fixes (same build, Tier 2, 512 samples):

| Scene | Lumina, fitted (centre) | SDFGI, fitted (centre) | Lumina's mean vs the reference | Best possible |
| :--- | :--- | :--- | :--- | :--- |
| Cornell box | 21.5 dB (19.5) | 18.9 dB (17.5) | 0.97x | 35.5 dB |
| Sponza | 22.7 dB (22.9) | 24.4 dB (23.9), 2.3x too bright before the fit | 0.81x | 33.8 dB |

Sponza scores lower for both than in the table above because the reference now carries the full sunlight, so it is
about three times brighter and every error weighs more against PSNR's fixed peak. What matters is the comparison:
Lumina's light level is now right in both scenes (the fit scales it by 0.89 and 1.03), and SDFGI is 1.6 dB ahead in
Sponza. Three quarters of Lumina's Sponza error is where it is too dark: the undersides of the upper galleries, the near
left wall and the pillar along the right edge of the frame. It is too bright on the far wall, and 30% of the error is
colour (the smears on the columns).

**Where Sponza's dark areas come from.** All three are surfaces seen at a grazing angle, and the integrate pass did
reject a grazing surface's own probes: it compared depths, which change fast across a probe spacing on such a surface,
and a pixel with no accepted probe got no light (8% of a floor seen from just above it, in a shader test). It now
measures a probe's distance from the pixel's tangent plane instead (#15). That fixes 0.3–0.6% of the pixels in the two
Gate 2 scenes and leaves their scores where they were, so it isn't the main cause. The main cause is light that never
reaches the screen: the sunlit floor that lights the gallery undersides is under the galleries or behind the camera.
The world-space radiance cache is meant to supply it, and it does light those undersides, but it also brightens the
rest of the frame (1.56x the default's irradiance at the median, up to 6x in streaks on the columns), so Sponza scores
21.9 dB with it on against 22.7 dB without. That cache is the next fix.

**The world-space cache leaked light from behind surfaces (fixed in #16).** Two leaks, each with a shader test that
fails without the fix:

- A cache cell whose centre sat less than half a cell behind a visible surface wasn't marked buried. Its rays started
  hidden behind the surface, and their first step read the surface's lit front as a hit, so the cell took that colour
  in all 64 directions and lit its surroundings like a lamp. Any cell behind the visible surface by more than 1% of its
  depth now counts as buried.
- A probe blended the 8 cells around it, including cells on the far side of its own surface (outside the room, inside a
  pillar). Classify can't always bury those, because from the camera they can line up with empty background, so a
  wall could light itself. Cells behind the probe's surface no longer count.

With both, turning the cache on improves Lumina in both Gate 2 scenes (Tier 2 GPU, same reference):

| Scene | Lumina, cache off | Lumina, cache on | SDFGI |
| :--- | :--- | :--- | :--- |
| Cornell box | 21.5 dB, 0.97x the reference's level | 22.1 dB, 1.34x | 18.9 dB |
| Sponza | 22.7 dB, 0.81x | 23.2 dB, 1.22x | 24.4 dB |

It still adds a quarter to a third too much light, and the streaks on Sponza's pillars are still there. One likely cause:
each cache texel always traces the centre of its patch of directions, so a small bright spot can stand in for the
whole patch. Spreading the rays over the patch helped Sponza (23.9 dB) but hurt the Cornell box (18.0 dB, 1.81x),
probably because the cache stores what the camera sees, highlights included, with no clamp against them as the
screen-space path has. The cache stayed off by default until the fixes further down.

**Sponza's extra light was the cache's hit thickness (fixed in #20).** The cache's update counted a ray as hitting a
surface when it was up to 25% of the view depth behind it (2 m at 8 m away), two and a half times the screen-space
trace's 10% (the effect's `thickness` setting). A cache ray passing behind a sunlit pillar half a metre thick therefore
recorded the pillar's lit face. The cache now uses the same thickness as the screen-space trace. With the cache on,
Sponza scores 23.75 dB at 1.05x the reference's light level (SDFGI 24.4 dB), and the Cornell box 22.2 dB, still 1.35x.
The cache costs about 0.07 ms on Tier 2.

The colour smears on Sponza's columns turn out to be the same missing light: the worst column's camera-facing side is
lit mostly from behind the camera (the large red drape and the warm floor), so without the cache it is half as bright
as the reference and greyer, and the drapes in view dominate what is left. What remains for the cache is the Cornell
box, where it adds light evenly to every surface. Coarse directions aren't the cause: doubling the cache's direction
resolution made the Cornell box worse. In an analytic open box run through the whole pipeline in the shader harness,
the cache lands within 8% of the exactly computed answer (0.95x with a bright hotspot on the ceiling, where the
screen-space path alone gets 0.60x), so the excess comes from something particular to the real scene and is still open.
The same test answers the firefly-clamp question: the clamp does throw away real light from a small, bright hotspot
when the rest of the hemisphere is dark (removed; see **Lumina no longer clamps fireflies** below).

**Gate 2 measured SDFGI in a colourless scene (fixed in #22).** Gate 2 took SDFGI's light from Godot's lighting-only
debug view, which swaps every material for Godot's grey default (albedo 0.6, roughness 0.8, metallic 0.2), and does so
in every pass except shadows: also where SDFGI captures the scene's colours. So SDFGI computed its bounce light as if
every wall were grey, with no red or green in the Cornell box and no coloured drapes in Sponza, while the reference had
them. Now every Gate 2 capture renders the reference's scene: matte (`--prism-diffuse-only`), no environment light
(ambient off and a black background, which GI rays that miss would otherwise pick up), and one bounce of GI
(`--prism-gi-single-bounce`: SDFGI's default bounce feedback computes several, while the reference and Lumina compute
one). SDFGI's light is the final image with SDFGI on minus off, Godot's unshaded view gives each surface's albedo, and
Lumina's irradiance and the reference's are multiplied by it, so Gate 2 compares bounce light as a viewer sees it. The
export now carries each material's specular level, so the reference's matte scene is matte too.

Gate 2 on the corrected measurement (Tier 2 GPU, 512 samples; Lumina's world cache off, the default then):

| Scene | Lumina, fitted (centre) | SDFGI, fitted (centre) | Lumina's mean vs the reference | Best possible |
| :--- | :--- | :--- | :--- | :--- |
| Cornell box | 28.4 dB (26.9) | 22.6 dB (22.0) | 1.07x | 41.7 dB |
| Sponza | 29.3 dB (29.5) | 34.9 dB (33.3) | 0.77x | 41.2 dB |

Seen fairly, SDFGI is good in Sponza: 5.6 dB ahead of Lumina, not the 0.6–1.6 dB the old measurement suggested, while
Lumina leads the Cornell box by 5.9 dB. SDFGI's light level is right in both (the fit scales it by 1.02 and 0.89). Most of the Sponza gap is light Lumina never sees from screen space (surfaces lit
from behind the camera, the gallery undersides): the world cache recovers some of it today (about 1.5 dB in a first
measurement), and the ray-query fallback on the custom build is what closes it.

Weighting by albedo lowers the error on dark surfaces, so these numbers sit higher than the old ones. The interim floor
moves from 20 to 25 dB by the same rule as before: above SDFGI's Cornell score and below Lumina's Sponza score.

**Lumina no longer clamps fireflies, and small bright patches don't flicker or leave blobs.** The clamp in the
integrate pass cut any direction much brighter than the rest of the probe, so it also cut the real light from a bright
wall when the rest of the room was dark. In an analytic black room lit by one wall, Lumina got 0.50x of the one-bounce
light computed by brute force, and a 4 px hotspot 0.03x. The clamp was there because one ray per direction hit a small
hotspot at full strength or missed it, and the probes that hit it turned into blobs. Every cascade level now traces a
radiance mip chain and samples each hit at the mip as wide as its ray's blur cone. Each texel of the chain also keeps
the nearest depth it covers, and a hit steps to finer mips while its texel takes in something well in front of it;
without that, the floor behind a bright object picked up the object's lit front through the blur. Near silhouettes
that check falls back to sharp mips, where one ray misses the hotspot again, so each direction is now traced by 2 x 2
sub-rays. In the harness the wall gets 0.69x and the hotspot 0.64x, spread evenly over the room, light still doesn't
leak behind objects, and a moving hotspot flickers a little more than before (0.047 relative, from 0.034).

| Lumina, Tier 2 | Cornell box, fitted (centre), level | Sponza, fitted (centre), level |
| :--- | :--- | :--- |
| Before | 28.4 dB (26.9), 1.07x | 29.3 dB (29.5), 0.77x |
| No clamp, mip chain, one ray per direction | 28.1 dB (26.7), 1.02x | 29.2 dB (29.5), 0.80x |
| The same with 2 x 2 sub-rays | 28.9 dB (27.5), 1.01x | 29.3 dB (29.6), 0.79x |

The last two rows share their references (SDFGI scored 22.5 and 34.9 dB in both); the first row's run had slightly
different ones (22.6 and 34.9). The Cornell box's blobs are gone: the dark smudge at the foot of the red wall and the
bright patch under the light. Sponza doesn't change, because its error is light from behind the camera. The price is
frame time: Lumina takes 2.0 to 3.9 ms across the five benchmark scenes on Tier 2, up from 1.1 to 1.8 ms, over the
2.40 ms budget in four of them. That is the chosen order: the best image first, then the cost comes back down.

**The trace is a fifth cheaper and the image holds.** Each cascade level now has its own timer
(`lumina_rc_trace_l0` to `_l3`). Before this change level 0 took about 0.10 ms on Tier 2, level 1 0.19, level 2 0.33
and the top level 0.59. Every level has the same number of texels and the levels below the top the same steps, but
each level's rays cover four times more screen than the one below, and the top level takes twice the steps. Level 0
now traces one ray per direction instead of 2 x 2 (unless it is also the top level), and the default steps per
interval drop from 8 to 6 (12 on the top level). The harness tests all pass. Gate 2 barely moves: 0.02 dB down in the
Cornell box (28.86) and 0.04 dB in Sponza (29.25), less than any other change tried here. Over four runs of the old
settings and three of the new, the trace went from 1.21 to 0.96 ms. Cornell, foliage and thin geometry are now under
the budget, volumetrics sits at 2.45 ms and Sponza at 2.76. Identical runs differ by up to 0.4 ms on a scene, so any
budget call needs several runs.

Some things were tried and left out. One ray on levels 1 or 2 fails the hotspot test (0.48x and 0.51x against its 0.6x
floor). One ray on the top level saves 0.5 ms but costs the Cornell box 0.5 dB and makes the thin-geometry scene's
wire mesh sparkle. Cutting the top level to 8 steps instead of 12 saves another 0.2 ms for 0.15 dB, and it darkens
Sponza, which already reads too dark. The harness's 128 x 96 scenes can't judge any of the top-level changes: its
interval starts 168 px from the probe, past their edge. Run at 512 x 384, the shipping trace gives a 4 px hotspot
0.55x of its light and lets 0.57x of the card's light through behind it at thickness 0.2, both outside the limits the
small scenes pass. (Those were the settings of the time. The harness now runs these scenes at 512 x 384 too; what it
found is under **The harness reaches the top level** below.)

**The world cache is on by default, and it still adds too much light to a small open room.** Turned on after the
trace changes above, it brought the Cornell box to 1.52x the reference's light level (27.18 dB) and Sponza to 0.97x
(30.82 dB), against 1.00x and 0.77x with it off. More than half of the Cornell box's extra came through directions
that leave the box by its open front, where there is nothing to see. The cache was missing two of the screen-space
trace's rules. It read each hit at a single pixel, so the one direction that pointed at a bright spot held the spot's
peak across its whole cone. It now samples the radiance mip chain at its cone's width. It also recorded the lit front
of any surface it passed just behind, which the trace counts as blocked. It now checks that the surface faces the ray.
Each fix has a harness test that fails without it. Together they bring the Cornell box to 28.96 dB at 1.38x, 0.1 dB above
the cache off, and Sponza to 30.45 dB at 0.92x, 1.2 dB above it. The cache's two passes cost 0.04 to 0.18 ms on Tier 2.

What's left is built into how the cache learns. It only sees the screen, so a ray that leaves the screen can't tell
empty space from something out of view, and the merge fills that direction from whichever neighbouring cells did see
something. That filling is what lights Sponza's camera-facing surfaces. In a box open toward the camera it is also
what adds the extra light. Weighting it by how many cells saw the direction brought the Cornell box to 1.21x but gave
back most of Sponza's gain (29.82 dB). The ray-query fallback can tell the two cases apart.

**On the custom build, the world cache traces the scene mirror.** Each of the cache's 16^3 x 64 directions traces a
ray through Lumina's scene mirror every frame (`lumina_ws_update_rt`), so no direction is ever unknown. A hit the
camera sees takes its radiance from the screen, as the march did. Any other hit is lit from the mirror's copy of the
scene's lights, with a shadow ray for each light that casts shadows, plus its emission. The mirror reads lights the
way Godot's GI does: bake mode Disabled leaves a light out, indirect energy scales it, and a directional light set to
Sky Only lights nothing. A one-sided surface seen from behind blocks the ray, so a probe inside a column sees nothing
instead of the room beyond it. Every hit also adds its albedo times the cache's own irradiance there, last frame's,
which a new pass averages from each cell's directions (`lumina_ws_irradiance`). That is a second bounce, then a
third, and it is what lights surfaces that only other surfaces light. Without ray queries the cache marches as before.

For a single-bounce comparison, `run_gate2.py --diffuse-bounces 1` holds Lumina to one bounce as well
(`world_multi_bounce_enabled`, turned off by the rig's `--prism-gi-single-bounce`), as it already did SDFGI. Each
outcome has a shader harness test on lavapipe, for which the harness learned to build acceleration structures,
and `tests/engine/run_world_cache_rt.sh` checks the whole pipeline: a light behind the camera lights the view, stops
when its bake mode is Disabled, and the wall's emission takes over; light that bounced twice off screen reaches the
view, and goes when `world_multi_bounce_enabled` is off. Not read yet: physical light units (the mirror warns),
AreaLight3D, a light's distance fade and cull mask, and the camera's exposure normalization, which Godot applies to
the on-screen light the cache takes but the mirror doesn't.

Single-bounce Gate 2 on the RTX 4060 Ti, the measure up to this change (512 samples, one session; fitted PSNR,
centre in brackets, then the mean light level against the reference):

| Scene | Cache marched | Cache traced | SDFGI |
| :--- | :--- | :--- | :--- |
| Cornell box | 28.97 dB (28.80), 1.38x | 29.25 dB (27.98), 1.11x | 22.46 dB (21.97), 0.78x |
| Sponza | 30.45 dB (30.60), 0.92x | 33.40 dB (31.71), 1.14x | 34.87 dB (33.36), 1.03x |

Sponza gains 2.9 dB and its gap to SDFGI drops from 4.4 to 1.5 dB, so Gate 2 still doesn't pass there. The Cornell
box goes from 1.38x to 1.11x the reference's light, but its fitted score barely moves and its centre loses 0.8 dB:
what's left there isn't the open front any more. Both scenes now come out brighter than the reference, by 11 and 14
percent. The compare images show no leaks or dark patches near the columns.

**Gate 2 now measures multi-bounce light (decided 2026-11-20).** Real light keeps bouncing, Cycles renders four
diffuse bounces by default, and both Lumina's traced cache and SDFGI bounce more than once as shipped, so the gate
now scores what a player sees: the reference renders four bounces, and Lumina and SDFGI keep their own.
`run_gate2.py` does this by default.

| Scene | Lumina, fitted (centre) | SDFGI, fitted (centre) | Mean light, Lumina / SDFGI | Best possible |
| :--- | :--- | :--- | :--- | :--- |
| Cornell box | 24.24 dB (22.81) | 19.77 dB (19.04) | 0.76x / 0.61x | 35.7 dB |
| Sponza | 32.52 dB (30.42) | 33.61 dB (31.97) | 0.93x / 0.89x | 40.1 dB |

Lumina leads the Cornell box by 4.5 dB and trails in Sponza by 1.1 dB, so Gate 2 still fails there. The interim
floor moves to 22 dB by the old rule, above SDFGI's Cornell score and below Lumina's Sponza score, about as far
above SDFGI as before. Scored this way, Lumina is too dark, most of all in the closed Cornell box: only the world
cache bounces more than once, while the screen-space levels near each pixel still see a single bounce. Bouncing
the screen-space levels' light too is the next step for the image.

The traced update and the mirror's GPU work cost 0.16 to 0.45 ms a frame on the 4060 Ti, against 0.02 to 0.12 ms
for the march. This session's whole-frame timings swung by 0.6 ms between runs and put even the marched cache over
2.40 ms in four scenes, so the budget needs the several-run timing that settled it in #33. The mirror also gathers
the scene on the main thread every frame now that the cache uses it.

**The harness reaches the top level.** With 8 px spacing and four levels, the top level's interval starts 168 px from
its probe, past the edge of the 128 x 96 scenes the harness had used, so none of its tests ever ran it. The bright
wall and small hotspot tests now also run at 512 x 384, and a shipping-settings card test checks the leak behind the
card against the exact answer instead of against zero, since the grey floor behind it gets real light of its own.
The exact answer is now computed in batches of pixels: at 512 x 384 it peaked at 4.1 GB, now 0.37 GB. At that size,
shipping settings:

| Test | Result | Limit |
| :--- | :--- | :--- |
| Bright wall, black room | 0.80x of the exact answer | 0.6x to 1.2x |
| 4 px hotspot (16 px here), black room | 0.68x, every surface 0.58x to 0.75x | 0.6x to 1.2x |
| Card, leak behind it | 0.10 of the light in front | under 0.25 |

All of these pass. What they show is that the top level loses light. With three levels, where level 2 is the top and
runs to the screen's edge, the wall room gets 0.87x and the hotspot room 0.77x; adding the fourth level drops them to
0.80x and 0.68x, on every surface. A level that only reaches further shouldn't darken anything, so
`test_the_top_level_adds_light_instead_of_losing_it` holds the fourth level to at least 97% of three levels' light.
It is marked as an expected failure (strict, so it reports when a fix makes it pass). Fixing this probably helps
Sponza too, which reads too dark.

The large scenes don't settle everything. Tracing the top level with one ray instead of 2 x 2, or with 8 steps
instead of 12, moves every ratio above by under 0.02 with four levels, while on the GPU the first made thin wires sparkle and the
second darkened Sponza. Sparkle is a frame-to-frame effect, so judging those two needs a moving test at this size,
not a mean. The large scenes add a minute or more to the lavapipe job.

**Where the top level's light went.** Three causes, measured in the 512 x 384 wall room:

- **Hits lost at every level boundary (fixed).** A level's steps sat at (i + jitter) / steps of its interval, so the
  last one fell short of the end. A ray crossing a surface after it was missed by its own level, and the next level
  started behind the surface, saw no crossing and called the direction empty. Each boundary lost hits, and a fourth
  level adds one. The steps now spread over (steps - 1 + jitter), so the last lands on the interval's end, at no
  extra cost. A trace test places each direction's crossing on screen exactly: before the fix, 17 of 59 crossings in
  the last quarter of an interval were missed.
- **Parents facing away (fixed).** The merge blends the four nearest parent probes, 64 px apart on the top level and
  often on another surface. A wall probe's ray into the wall starts behind it and finds nothing, so floor probes
  inherited "empty and black" for every direction into the wall. The merge now leaves out a parent whose surface
  faces away from the direction, as long as the parents left carry at least a tenth of the bilinear weight; without
  that floor, a parent the depth test had nearly rejected became the whole answer and the card test leaked. It reads
  the normal buffer, which the C++ now binds.
- **Parallax (open).** A parent's interval starts 168 px from the parent, not from the child. When a bright surface
  is closer to the parent than that, the parent misses it while the child found its own interval clear. Tracing the
  top level at level 2's own probe positions recovers most of the rest (0.865x against 0.830x), so this is the bulk
  of what's left. The usual fix traces each parent interval from the child's position, about four times the merge's
  reads, or overlaps the intervals.

Shipping settings, fraction of the exact answer:

| Scene | Before, 3 / 4 levels | After, 3 / 4 levels |
| :--- | :--- | :--- |
| Wall room, 128 x 96 | 0.69 / 0.69 | 0.75 / 0.74 |
| Wall room, 512 x 384 | 0.87 / 0.80 | 0.89 / 0.83 |
| Hotspot room, 128 x 96 | 0.64 / 0.64 | 0.67 / 0.67 |
| Hotspot room, 512 x 384 | 0.77 / 0.68 | 0.77 / 0.72 |

The card's leak at 512 x 384 fell from 0.10 to 0.07 of the light in front. The top level still lost light, so
its test stayed an expected failure. These two fixes leave the trace's cost as it was; the merge reads four normals
per texel more.

**All of it together.** This section and the next two were written on separate branches, each measured without the
other's changes. The same harness scenes, measured again with everything in (shipping settings, lavapipe):

| Test | Measured apart | Together |
| :--- | :--- | :--- |
| Wall room, 128 x 96, 3 / 4 levels | 0.75 / 0.74 | 0.90 / 0.90 |
| Wall room, 512 x 384, 3 / 4 levels | 0.89 / 0.83 | 0.89 / 0.88 |
| Hotspot room, 128 x 96, 3 / 4 levels | 0.67 / 0.67 | 0.66 / 0.66 |
| Hotspot room, 512 x 384, 3 / 4 levels | 0.77 / 0.72 | 0.78 / 0.73 |
| Far (left) wall of the wall room, 512 x 384 | 0.99x | 1.02x |
| Card, leak past the exact answer, 512 x 384 | 0.07 of the light in front | none (-0.01) |
| Card, floor behind it, 96 x 64 to 512 x 384 | 0.7–1.2x | 0.72–1.11x |
| Pillars, Lumina's share through them, 512 x 384 / 1024 x 768 | 1.06x / 1.07x | 1.10x / 0.94x |
| Grey room, every bounce counted, frame 4 | 0.78x | 0.79x (0.81x by frame 6) |
| Saturated red box, settled | 1.65x | 1.77x |

Four levels now light the 512 x 384 wall room to 98.8% of three levels' light, over the 97% bar of
`test_the_top_level_adds_light_instead_of_losing_it`, which runs as an ordinary test now. The hotspot room still
gets less from four levels than from three, so the top level's loss isn't closed.

One ray per direction suits only a top level with 1024 directions. With three levels the top is level 2, with 256,
and one ray there left the hotspot room at 0.58x against 0.78x with 2 x 2 (0.38x against 0.68x with two levels).
A top below level 3 keeps 2 x 2, and a test holds two and three levels to it. With four levels one ray costs
little: 0.73x against 0.74x.

At 128 x 96 the top level never traces, so that row's jump is the lone path: in the wall room it takes 34% of
level 0's probes and over 80% of levels 1 and 2 at that size, against 0%, 1.3% and 33% at 512 x 384. The 128 x 96
variants now mostly test that path, which 1080p seldom takes; judge changes to the cascades by the 512 x 384 rows.
None of this is measured on the GPU yet: Gate 2 should rise in both scenes, most in the closed Cornell box.

**The floor behind an object took the light of its lit front (fixed after #36).** The harness's card test (a bright
red card standing on a grey floor) passed at 96 x 64 and leaked at the other sizes tried: 7.3x the exact light on the
floor behind the card at 128 x 96 and 3.5x at 256 x 192. Neither the integrate pass nor the trace's thickness test
was the cause. On a floor seen at a grazing angle one probe spacing on screen is most of a metre, so at 128 x 96 the
level-1 probes sat 0.1 m in front of the card and saw its lit face, while the level-0 probes they served were 0.6 m
behind it. The merge's depth weights rated every parent there a poor match (0.19 at best). Then it normalised the
least poor one to full weight. Now a probe that no parent can stand in for (bilinear times depth weight under 0.3)
traces on to the edge of the screen by itself, with twice its level's steps and 4 x 4 sub-rays per direction, and takes
no parent light at all. The floor behind the card gets 0.7–1.2x the exact light at every size from 96 x 64 to
512 x 384, and a harness test holds 128 x 96 and 256 x 192 to 0.5–1.5x of it. To confirm on the GPU:

- **Cost:** in the card scene at 1080p, 0.1% of level-0 probes and 3.5% of level 2's take this path. Grazing floors
  take it more, higher up: where a floor runs 40 m to a back wall, 1.5%, 12% and 25% of the floor probes on levels 0
  to 2, near the horizon. Each traces 16 rays with twice the steps across the whole screen where it used to trace
  one to four over its interval. With a world cache, each level below the top also gets a world-merge pass, which
  every probe but the lone ones leaves after six depth reads. Time the trace and world-merge passes over several
  runs, Sponza's open courtyard most of all.
- **Gate 2:** at first those probes lost the world cache as well, since it reaches the screen levels only through the
  merge. On the custom build a lit wall behind the camera then left the floor black in
  `tests/engine/run_world_cache_rt.sh`, where at 320 x 180 most floor probes are lone. A lone probe now hands on its
  rays' real transmittance; the screen merge gives it no parent light, and where there is a cache `lumina_ws_merge`
  lights what its rays left clear on every level below the top, as it does the top level. The engine test passes
  again on the 4060 Ti, and three harness tests hold the pieces. Check both scenes' scores, and look at the compare
  images around Sponza's pillars and the Cornell box's blocks. The cache is sampled at the lone probe's own position,
  from the nearest 1 m cells in front of its surface, and no test covers a card with a cache, so check too that the
  floor behind an object doesn't pick up the cache's light from its lit face.

**The screen-space levels now bounce light more than once.** Godot's colour buffer holds direct light only, so
every screen level traced a single bounce while Gate 2 scores four. The radiance copy now adds last frame's
denoised GI times the albedo proxy (and the effect's intensity) to every pixel it can reproject onto the same
surface, the light the viewer saw that pixel reflect, so each frame adds a bounce. In a harness room with grey
walls of albedo 0.5, Lumina gets 0.78x of the exact light with every bounce counted (`irradiance_truth` now
path-traces later bounces), against 0.49x before, and it settles by the fourth frame. The proxy reads a saturated
colour as albedo 1 in its channel, and in a closed red box that ran up to 2.8x the walls' own light, so the
bounce caps it at 0.8 (1.65x). `screen_multi_bounce_enabled` turns it off; the rig's `--prism-gi-single-bounce`
does, for the single-bounce comparison. To confirm on the GPU:

- **Gate 2:** both scenes' scores and light levels, the Cornell box most of all (it was 0.76x the reference's
  light, too dark for want of bounces). The albedo proxy's errors now count once per bounce.
- **Settling:** `tests/check_gi_convergence.py` after a light switches on. Each bounce arrives a frame later,
  through SVGF's history as well, so it may take longer to settle than the 1 frame measured before.
- **Cost:** four more texture reads per pixel in the radiance copy, likely too small to see.

Two fixes to it since, both with harness tests that failed before them:

- **The ray-traced cache counted that light twice.** Its hits on screen read the radiance mips, which now hold last
  frame's GI bounced off each pixel, and then added albedo x the cache's irradiance as well. They add the cache's
  light only while the screen-space bounce is off. Gate 2 with both bounces on is below.
- **It could run away above an intensity of 1.25.** The bounce scales by the effect's intensity, up to 4, and with
  only the albedo capped at 0.8 a closed room gains light every frame once 0.8 x intensity passes 1: 0.5 to 44,000
  in 20 frames at intensity 4. The cap now applies to albedo x intensity, and the saturated box settles at 1.77x at
  intensity 4, as at 1.

**Measured on the 4060 Ti after #37 (2026-11-27).** Gate 2 with the custom editor, four diffuse bounces and 512
samples, the same command as before #37:

| Scene | Lumina, fitted | Before #37 | SDFGI | Lumina's light against the reference |
| :--- | :--- | :--- | :--- | :--- |
| Cornell box | 26.00 dB | 24.24 | 19.77 | 1.02x (0.76x before) |
| Sponza | 31.47 dB | 32.52 | 33.61 | 1.17x (0.93x before) |

The Cornell box passes and Sponza falls further behind SDFGI. Sponza alone at each of #37's commits, where the first
and last points reproduce the full runs exactly:

| Commit | Sponza | Light |
| :--- | :--- | :--- |
| Before #37 | 32.52 dB | 0.93x |
| Interval-end and facing-parent fixes | 32.42 | 0.93x |
| Lone probes | 32.04 | 0.91x |
| One ray and fewer steps at the top | 31.85 | 0.89x |
| Screen-space bounce | 31.25 | 1.15x |
| The fixes after combining | 31.47 | 1.17x |

The screen bounce costs Sponza most and gains the Cornell box most. With it off they score 32.11 and 24.27 dB; at half
strength 31.90 and 25.16, with Sponza's light exactly right (1.01x). So in Sponza it puts light in the wrong places,
not just too much. The albedo proxy was the first suspect, so the bounce now takes each pixel's albedo from the scene
mirror where a camera ray through the pixel hits it (`lumina_rt_albedo`, the Ray-Traced Albedo view's pass), and the
proxy elsewhere. The Cornell box then scores 25.48 dB at 1.00x the reference's light, and Sponza 31.76 dB at 1.05x
(31.45 dB raw, up from 29.81). Sponza is still below the bounce off, so the rest of the bounce's error is screen
space's own, repeated every bounce: it bounces light only off what is on screen and drops it where pixels come into
view. The albedo rays, one per pixel per frame, cost 0.12 to 0.26 ms (below).

**Timed over several runs (2026-11-27).** The telemetry now keeps each pass's last 32 frames and exports their median,
and each stage as the sum of its passes' medians (below). The validation runner and the editor dock read those, so a
single slow or fast frame no longer decides a reading. With nothing but the desktop on the 4060 Ti and the three
builds interleaved, three runs each, this is Lumina's cost as the sum of its passes' medians (the measure #33 used),
median of the three runs:

| Scene | Before #37 | After #37 | Main, with #38 |
| :--- | :--- | :--- | :--- |
| Cornell box | 1.91 ms | 2.13 | 2.33 |
| Foliage | 2.13 ms | 2.36 | 2.33 |
| Thin geometry | 1.47 ms | 2.15 | 2.26 |
| Sponza | 2.31 ms | 2.75 | 2.88 |
| Volumetrics | 2.14 ms | 2.38 | 2.66 |

A scene's runs now agree to within 0.35 ms and often to 0.05, where one frame per run swung by up to 1.7. Every
scene was under the 2.40 ms budget before #37; on main Sponza and volumetrics are over. #37 costs 0.2 to 0.7 ms,
all of it in the trace of levels 0 to 2, which takes 0.5 to 0.85 ms more (level 0 alone goes from 0.02-0.03 ms to
0.20-0.31), while the top level's cheaper trace takes back 0.23 to 0.46. The lone probes are the change in #37 that
traces those levels further, to the screen edge with twice the steps and 4 x 4 sub-rays, but the timing wasn't
bisected. #38's albedo rays cost 0.12 to 0.17 ms, and 0.26 in the volumetrics scene.

Each frame's total over Lumina's passes has a median 0.1 to 0.7 ms above that sum (Sponza on main: 3.56 against
2.88 ms). The raw 32 frames of every pass show why. In most frames one pass runs about 0.45 ms long (0.2 to 0.57
for the middle half), a different pass each frame, and the gap's size has nothing to do with the pass's own
(correlation 0.05): the 0.03 ms composite came out at up to 0.5 ms and the 0.06 ms world-cache merge at 0.9. That
is the GPU switching to another client partway through a pass, the desktop on this machine, not Lumina's work. A
stage's exported median is now the sum of its passes' medians, which leaves those gaps out, and the budget check
reads it.

**Lone level-2 probes trace 2 x 2 (2026-11-27).** The lone probes' 4 x 4 sub-rays were 90% of what lone probes
cost. On the 4060 Ti, Sponza's levels 0 to 2 took 1.35 ms with them, 0.55 ms with every lone probe at its level's
own sub-rays and 0.44 ms with no lone probes. Lone probes on level 2 now trace 2 x 2, as many rays as the top
level traces, and levels 0 and 1 keep 4 x 4. In the harness at 512 x 384 that gives the card scene's lone level-2
pixels 3.6% less light (0.78x the exact light against 0.81x), and the bright-wall and small-spot rooms move by
under 1%. Gate 2 doesn't move: 25.48 dB in the Cornell box and 31.76 dB in Sponza, at the same light level.
Spreading the 4 x 4 over four frames, a quarter each frame, was tried first and dropped. It matched all 16
sub-rays on average, but after SVGF the lone pixels flickered by 7 to 32% wherever they saw a small bright spot,
because the swing tripped the temporal pass's lighting-change reset.

| Scene | Main | Lone level 2 at 2 x 2 |
| :--- | :--- | :--- |
| Cornell box | 2.32 ms | 2.12 |
| Foliage | 2.34 ms | 2.27 |
| Thin geometry | 2.29 ms | 2.08 |
| Sponza | 2.88 ms | 2.48 |
| Volumetrics | 2.65 ms | 2.57 |

Three runs each, interleaved, as above. Level 2's trace goes from 0.42-0.69 ms to 0.17-0.30. Sponza is now 0.08 ms
over the budget and volumetrics 0.17 over; its level 2 saved 0.21 ms, but its other passes came out higher in
these runs. The other three scenes are under.

**Where Sponza's gap to SDFGI sits (2026-11-28).** Scored against the saved Cycles reference, 5% of the frame holds
95% of the gap. About 60% of it is the outer walls of the upper galleries, at 0.64x the reference's light. Sun on the
gallery floors lights them, and the camera, standing below those floors, never sees it. Another 30% is the back wall
beside the right colonnade, at 1.68x. The cache on its own lights that wall at 1.08x, so the extra comes from the
screen trace. Thickness trades the two against each other: at 0.02 the back wall drops to 1.09x and the gallery walls
to 0.54x, and at 0.2 they rise to 1.90x and 0.90x.

**The world cache has two levels (2026-11-28).** It was one 16^3 grid at 1 m around the camera. In Sponza that covers
z = -1 to 15 while the courtyard runs to z = -9.5, so the far half of the galleries got nothing from it. A throwaway
32^3 grid at 1 m lit those walls at 1.01x and scored 32.81 dB. Its update took 0.88 ms against 0.14, though. The
cache now keeps a second 16^3 grid at 2 m, stacked under the first in the same atlas, which reaches 16 m from the
camera. A point reads level 0 inside that grid, level 1 beyond it, and a blend of the two across level 0's last two
cells. Three harness tests hold it: a wall only level 1 reaches, the handover down a floor, and level 1's probes
being traced. Gate 2, scored against the Cycles references of the last full run (Tier 2, four bounces, 512 samples):

| Scene | Two levels | Main | Lumina's light against the reference |
| :--- | :--- | :--- | :--- |
| Cornell box | 25.48 dB | 25.48 | unchanged |
| Sponza | 32.44 dB | 31.76 | 1.22x (1.05x before) |

The gallery walls now get 1.00x their light and the gap to SDFGI drops from 1.85 to 1.17 dB. Everything the cache
didn't reach before gets brighter, though, the back wall most: 1.76x, against 1.42x on main and 0.82x for SDFGI. The
cache alone puts that wall at 1.71x, so its extra light isn't only the screen trace's, and raw PSNR falls from 31.44
to 30.30 dB. Two settings change the picture:

- **The screen-space bounce off:** Sponza scores 33.31 dB (33.04 raw) at 1.06x, 0.30 dB short of SDFGI, and the back
  wall falls to 1.46x. The Cornell box drops to 24.27 dB at 0.77x, as before the second level. With the cache
  reaching the whole courtyard, the screen bounce now costs Sponza 0.87 dB.
- **Thickness 0.05:** Sponza scores 33.08 dB (31.70 raw, 1.17x) and the Cornell box 25.42.

| Scene | Main | Two levels |
| :--- | :--- | :--- |
| Cornell box | 2.13 ms | 2.18 |
| Foliage | 2.25 ms | 2.31 |
| Thin geometry | 2.04 ms | 2.25 |
| Sponza | 2.50 ms | 2.75 |
| Volumetrics | 2.43 ms | 2.50 |

Three runs each, interleaved, with nothing else on the GPU. The second level costs 0.08 to 0.18 ms, all of it in the
cache's update; the rest of thin geometry's 0.21 is noise in other passes. Sponza is now 0.35 ms over the budget and
volumetrics 0.10 over. Two rewrites of the a-trous denoiser that keep its output didn't help: a shared-memory tile
ran 1.6x slower, and folding its weights into one exponential was within noise.

**The screen bounce wasn't what over-lit Sponza (2026-11-28).** With two cache levels, turning the screen-space
bounce off scored Sponza 33.31 dB and the Cornell box 24.27. Single-bounce Cycles references show why that's the
wrong fix. Lumina's bounces after the first came to 1.16x the reference's in Sponza and 0.73x in the Cornell box, so
nothing is counted twice. The excess was in the first bounce: 1.24x in Sponza, 1.14x in the Cornell box. Without the
screen bounce most later bounces go, which cancels that excess in Sponza and leaves the Cornell box a tenth of its
later bounces.

Part of the first bounce's excess was the measurement. The matte scene set roughness 1 but left Godot's default
Burley diffuse on, which brightens surfaces lit and seen from similar angles, while Cycles renders Lambert. Godot's
direct light came out 1.11x Cycles' on average and up to 1.14x where the lamps shine. Lumina bounces Godot's direct
light, so its score paid for the difference; SDFGI's didn't, since Burley doesn't touch how Godot shades GI. The
matte scene is Lambert now, the two renderers' direct light agrees to within 1%, and Gate 2 reports that agreement as
`direct_light_ratio`, flagged past 3%.

The rest is Lumina's. Sponza's back wall gets 1.63x its first bounce from the screen trace alone and 1.91x from the
cache alone, and the cause isn't found yet. The screen trace's thickness, a tenth of the view depth, counted rays
passing up to a metre behind lit pillars at Sponza's depths as hits. It is 0.05 now. The seven harness tests that
hold the shipped thickness pass at it, the thin-geometry and foliage scenes show no visible change (their GI moves by
5% and 1%), and Sponza's colonnade wall goes from 1.84x to 1.57x. The harness room where pillars hide behind one
another wasn't measured again; a thinner thickness lets more light cross them there.

Gate 2 on the 4060 Ti with fresh Cycles references (four bounces, 512 samples) and the Lambert matte scene:

| Scene | Lumina, thickness 0.05 | Lumina, 0.1 | SDFGI | Lumina's light against the reference |
| :--- | :--- | :--- | :--- | :--- |
| Cornell box | 25.52 dB | 25.62 | 19.94 | 0.83x |
| Sponza | 33.74 dB | 33.25 | 33.61 | 1.06x |

Lumina beats SDFGI in both scenes for the first time. Every earlier table in this file used the Burley matte scene,
which put Lumina 0.1 dB (Cornell box) to 0.8 dB (Sponza) below what this measure gives.

Thickness costs nothing measurable: in three interleaved runs of each, every scene's Lumina time stayed within
0.04 ms (Sponza 2.78 ms against 2.81, volumetrics 2.58 at both). These runs read 0.06 to 0.08 ms higher than the
two-level timing above for the same build, so Sponza is 0.35 to 0.40 ms over the budget and volumetrics 0.10 to 0.18
over.

**The albedo rays look only where Godot drew (2026-11-28).** The screen bounce's albedo rays ran from the near plane to
the far plane, but all they need is the surface Godot drew at the pixel. Each now looks for it within 2% of the depth
buffer's depth there, and sky pixels trace nothing. That changes what they find where the scene mirror lacks what
Godot drew. The foliage scene's leaves are a MultiMesh and the volumetrics scene's sparks are particles, neither
mirrored yet, and the full-length rays went straight through them: the lower half of the foliage scene took the
ground's albedo. Those rays miss now and the bounce keeps the proxy there, the leaf's own colour. The foliage scene's GI
gains 7% on average, green light between the leaves, and looks otherwise the same; the volumetrics scene's doesn't
move. Elsewhere the two agree. The Ray-Traced Albedo view differs on 22 to 469 pixels along silhouettes in the other
three scenes, the scene-mirror engine test still matches Godot's unshaded view on every pixel, and Gate 2 doesn't move
(25.52 and 33.74 dB). Four harness tests hold the new behaviour, two of which fail on the old rays.

| Scene | Albedo rays before | Windowed |
| :--- | :--- | :--- |
| Cornell box | 0.151 ms | 0.134 |
| Foliage | 0.128 ms | 0.083 |
| Thin geometry | 0.152 ms | 0.092 |
| Sponza | 0.179 ms | 0.173 |
| Volumetrics | 0.261 ms | 0.150 |

Median of three interleaved runs each. Sponza's rays gain almost nothing, so Sponza stays 0.40 ms over; volumetrics
comes to 2.51 ms, 0.11 over. Whole-frame sums were noisier than usual in these runs: thin geometry's level-1 trace
swung between 0.35 and 0.80 ms on either build, and the GPU sat at 44% busy with nothing of Lumina's running.

**Lone level-1 probes stay at 4 x 4.** At 2 x 2 they would save Sponza 0.17 to 0.24 ms, but the harness's small-spot
room at 128 x 96, where 92% of level 1's probes are lone, then gets 0.55x its exact light against 0.66x, below the
test's floor of 0.6. At 3 x 3 it gets 0.61x, too close to the floor to build on. At 512 x 384 neither changes the
small-spot or bright-wall rooms, and 2 x 2 brings the card's lone pixels nearer the exact light (0.72x against 0.63x).
A small bright light seen mostly by lone probes is what their extra rays are for, so they keep them.

**MultiMesh in the scene mirror (2026-11-28).** Every MultiMesh instance Godot draws is now a TLAS instance of its
own, sharing the mesh's BLAS, with the node's materials and its instance colour, which multiplies the vertex colour as
Godot's shaders do (custom data and 2D transforms aren't read). The scene-mirror engine test draws a MultiMesh whose
buffer is set whole, as a scene file loads one, coloured per instance and carrying custom data, and the same MultiMesh
under an override material. It moves, recolours and hides instances along with the other changes, then changes nothing
but instances, and matches Godot's unshaded view on every pixel each time; the build before differs on 4,046. A
MultiMesh loaded from a scene keeps no copy on the CPU, and reading its buffer would read it back from the GPU every
frame, so the mirror reads one instance first, which makes Godot keep the copy as setting instances one by one does.

**Skinned and blend-shape meshes in the scene mirror (2026-11-28).** Animated characters are in Lumina's ray-traced
scene now, in the pose Godot draws them in. Engine patch 0010 lets an extension read what Godot's skinning pass wrote:
`RenderingServer.instance_get_deformed_surface_buffer` gives the buffer one surface of a mesh instance was skinned into
(one of two when motion vectors are on) and `instance_get_deformed_surface_version` the frame it was written. Both work
on the render thread only, so a call during the draw never flushes commands queued for the next frame. Every
MeshInstance3D drawing a skinned or blend-shape ArrayMesh gets a copy of that mesh of its own in the mirror's pools.
The first time Lumina asks for the scene in a frame, Godot has already skinned everything the frame draws. The mirror
then compares each copy's version with Godot's, copies the instances that changed with a compute pass
(`lumina_scene_deform`: positions and normals from Godot's buffer, UVs and colours from the rest pose), rebuilds
their BLASes, built for speed of building, and then the TLAS. Nothing is freed at that point, since the passes may
already hold the scene's uniform set; copies get their room in the pools at the start of the frame instead. An
instance Godot hasn't skinned yet traces the shared rest-pose BLAS.

The scene-mirror engine test adds two columns skinned to one mesh, each on a skeleton of its own (one textured with
bands to show the copied UVs), and a vertex-coloured panel with a blend shape, all posed from the first phase. They
pose again among phase B's changes, come back posed after the mirror releases and starts again, and in a new phase E
nothing changes but the poses. The ray-traced albedo matches the unshaded view to one pixel in every phase; main's
build differs on 1,329 to 1,495. Two things in the test are easy to get wrong. A MeshInstance3D made in code has an
empty skeleton path in 4.7 and draws its mesh unskinned, so the first draft matched without testing skinning at all.
And a minified, mipmapped texture on a thin skinned column differs between the views at grazing angles, where the
rasterizer filters anisotropically and the rays pick a mip by cone, so the bands have no mipmaps and only change along
the column.

Reading Godot's buffer in that compute pass, after the frame's draws had read it as vertex input, set off a validation
error (VUID-vkCmdPipelineBarrier-srcAccessMask-02815). For two different reads of a buffer, RenderingDevice's graph put
the first read's access into the barrier but not that read's stage, since the second read doesn't wait on the first.
The access was the wrong one anyway: the second read needs the frame's last write made visible, and gets that now
(patch 0011). Stock Godot only reaches this case when a buffer is read two different ways in one frame.

Costs on the Tier 2 machine: the five benchmark scenes, none of them skinned, time the same as main's build
(`compare_builds.py`; scene 03 settled over five rounds at 2.18 ms against 2.19), and Gate 2 scores the same (25.52 dB
fitted on the Cornell box, 33.74 on Sponza). A character that moves costs GPU time every frame it moves: in a scratch
scene of tubes of 8,192 triangles re-posed every frame, `lumina_scene_deform` took 0.46 ms for 16 and 1.67 ms for 64,
about 0.03 ms each, and the viewport's CPU time didn't change. The pass counts toward Lumina's budget, and its copies,
BLAS builds and TLAS build aren't timed apart. At 64 tubes it rebuilds 524,288 triangles a frame, so a BLAS refit in
place of the full build (RenderingDevice only builds from scratch) is the first thing to try if crowds need it. A
character that holds still costs nothing.

Limits: Godot skins only what it draws, in a camera or a shadow, so a character off screen keeps the last pose it was
drawn in, and the GI sees it there until it comes back. Only the first viewport to ask in a frame brings poses in, so
a character seen only in a later viewport is a frame late. A copy costs 16 bytes per triangle corner and 16 per
vertex, on top of the shared mesh, whether or not the instance moves; an instance of a skinned mesh without a skeleton
path traces the shared mesh and gets none. A deforming mesh with compressed vertex attributes stays in its rest pose;
Godot's importers never compress one.

The foliage scene's leaves are in its GI now, at a price. The albedo rays find them (0.08 ms before, 0.28 to 0.30
now), most of it spent walking the BVH through hundreds of overlapping leaf cards: counting them opaque inside the
depth window saved only 0.05 ms, so the alpha test stays. The world cache's rays stop and bounce on them (0.25 to 0.35
ms), and the TLAS is rebuilt every frame because they sway (the mirror's own pass, 0.03 to 0.11 ms). The scene goes
from about 2.3 ms to 2.6 or 2.7, over the 2.40 budget, while its final image barely moves: 0.5% of pixels by more than
8 levels, as the leaves are lit mostly by the sun. No other scene moves.

On the CPU, a TLAS build cost about 0.4 us per instance, nearly all of it inside RenderingDevice::tlas_build, and
10,000 instances added 4.1 ms to the frame. Engine patch 0008 removes most of it: Vulkan's instance write set each
bitfield straight into mapped, write-combined memory, which reads the memory back, and looked up the BLAS's address
for every instance. The engine's loop for 10,000 instances went from 3.5 ms to 0.15. The mirror sets only the instance
fields that changed, keeps tlas_build's array between frames, and keeps its TLAS outright when no instance or mesh
changed (the engine test's instance-only phase fails without that check). 10,000 MultiMesh instances that hold still
now add about 0.1 ms to the frame. With one of them moving every frame, the mirror spends about 1.0 ms of CPU (0.3
gathering on the main thread, 0.2 filling, 0.5 in tlas_build), against 4.4 before. `gi_mode` Disabled keeps a dense
MultiMesh such as grass out of the mirror.

**The cache read its hits on screen through a blur that took in what lay behind them (2026-11-29).** Sponza's end
wall, sunlit and facing the camera, got 1.35x its light in Gate 2 and 1.55x its first bounce. Godot's direct light
agrees with Cycles' to within 1% almost everywhere in the frame, so the bounce started from the right light. The
error was in how the cache read it. Its ray-traced update took a hit the camera sees from the radiance mip chain at
the width of the texel's cone, 36 degrees, which at Sponza's distances is a block a few hundred pixels across. A mip
holds the average colour of its block and the nearest depth in it, and a read steps to finer mips only while the block
holds something nearer than the hit. Anything farther is averaged in. A ray from the end wall that hit the floor in
front of it read a block holding the sunlit wall itself, so the wall lit itself through the floor. The read was a
second blur besides: each texel's ray already moves across its cone from frame to frame, and the running average
covers the cone.

`lumina_ws_update_rt` now reads such a hit at the hit alone, from the finest mip. Lit from the scene mirror instead of
the screen, the cache gives the same result (35.11 dB first bounce, against 35.10), so the mirror's lights and
Godot's agree and the excess was all in the read. A harness test holds it: a dark card that hides a bright wall from
the probe, with the wall showing round it on screen, read 0.997 against the card's 0.1 before. Gate 2 against the
Cycles references of the last full run (Tier 2, four bounces, 512 samples):

| Scene | Read at the hit | Main | Lumina's light against the reference |
| :--- | :--- | :--- | :--- |
| Cornell box | 25.48 dB | 25.52 | 0.84x (0.83x on main) |
| Sponza | 33.99 dB | 33.74 | 1.05x (1.06x on main) |

Sponza's raw score goes from 33.52 to 33.85 dB and its centre from 32.22 to 32.46, and it leads SDFGI by 0.38 dB
where it led by 0.13. The end wall comes down to 1.28x. The Cornell box moves by 0.04 dB. Neither scene changes more
between frames than on main (frames 48 and 52 differ by 1.62% against 1.56% in the Cornell box, 2.87% against 2.82%
in Sponza). The marching cache, for GPUs without ray queries, keeps its cone-wide read: its directions don't move, so
the read is its only filter, and it has the same blur.

Two more faults found on the way, neither fixed yet:

- **The screen trace reads its hits the same way.** With each mip averaging only the nearest depth layer in its block,
  so that a read gets the layer its hit is in, Sponza reaches 34.21 dB together with the change above and its end wall
  1.21x. The Cornell box loses 0.6 dB, though. Its ceiling light hangs below the ceiling and is lit from close by, and
  a floor probe's cone toward it sees mostly ceiling, which the nearest layer leaves out. Whether a farther surface
  belongs in the read depends on whether the probe can see it, and the depth layer alone can't say.
- **The integrate pass weights each direction by the cosine at its texel's centre.** That is exact for uniform light
  only. Level 0 has 16 directions, and for a wall facing the camera all the weight goes to the four around its
  normal, where the exact solid-angle weights give those four 0.77 and the eight that straddle the horizon 0.23.
  Exact weights made Sponza brighter, not darker (1.19x, the end wall 1.58x), because a direction that points into a
  probe's own surface carries that surface's light: the level-0 ray hits the surface it starts on, and at the top
  level the cache answers from in front of the surface. The two have to be fixed together. `lumina_ws_irradiance`
  weights the cache's 64 directions the same way, off by at most 0.03 a direction.

2. Commit the reviewed reference images so visual regressions can be caught. Optionally add a self-hosted runner on
   a GPU machine, but only for manual runs and pushes to `main`: the repository is public, and a self-hosted runner
   must never run pull requests from forks.
3. Next, in order:
   - bring Sponza (0.40 ms over) and volumetrics (0.11 over) under the 2.40 ms Tier 2 budget without losing the image:
     the a-trous denoiser (0.35 to 0.58 ms), the world cache's update (0.19 to 0.32 ms with two levels) and the lone
     probes' 4 x 4 on levels 0 and 1 (0.16 to 0.28 ms a level, which both levels need: above) are the biggest costs
     left. Time each change against the build before it with `tests/compare_builds.py` and score it with `run_gate2.py
     --reuse-references`. The top level now traces one ray per direction instead of 2 x 2, a quarter of its rays: in the
     harness at 512 x 384 and 1024 x 768 it lights the rooms within 3% of before and flickers no more (two tests hold
     it). It also takes as many steps as the other levels now, not twice as many: in a room whose back wall shines
     through a row of thin pillars, twice the steps let more light through the pillars (1.23x the exact share against
     1.10x, tested). Together that is an eighth of the top level's old trace, and on the 4060 Ti it now takes 0.04 to
     0.09 ms against 0.28 to 0.55 before. Both changes were tried on the GPU before the harness reached the top level
     (above): one ray made thin wires sparkle and fewer steps darkened Sponza. Neither harness test moves thin geometry,
     so watch the wires in motion and Sponza's light level.

     One limit found on the way, not fixed: pillars that hide behind one another from the camera (looking down
     a colonnade) are missing from the depth buffer, so light crosses them. In the harness, the wall beside such
     a colonnade gets 1.5x its exact light (a thickness of 0.3 instead of 0.1 brings it to 1.0x, at the cost of
     blocking light everywhere else). Screen space can't see them; the ray-traced world cache can, so it may
     explain part of what's left of the smears on Sponza's columns;
   - the parallax that is left of the top level's light loss (above): its test passes with 1.2% to spare, and the
     hotspot room still gets 0.73x from four levels against 0.78x from three; then a moving wire test at 512 x 384,
     so the top level's sub-rays and steps can be judged off the GPU;
   - the custom Godot build (next section), with CI that builds the Linux editor and the Linux and Windows export
     templates;
   - on the custom build, what's left of Gate 2's images: Sponza's end wall, still 1.28x its light, with the screen
     trace's mip reads and the integrate pass's weights (above); the Cornell box's later bounces, 0.73x the
     reference's; the 0.4 dB the lone probes and the cheaper top level cost Sponza; the mirror's albedo in the
     composite too, where the proxy still shades the final image; and a specular term so metals reflect bounced
     light, to finish Gate 2;
   - Track B wired up for Gates 3 and 4, then Gate 5.

## Custom Godot build (decided 2026-11-19)

Track B can't run as a GDExtension: it has to replace Godot's opaque pass, and Godot's `RenderingDevice` has no
mesh-shader stage and no indirect-count draws (through 4.8). So:

- Prism RP becomes a Godot engine module, plus a small, separate patch set on Godot 4.7.2 that adds the mesh-shader
  stage and indirect-count draws. Keeping the patches separate keeps them small enough to carry to later Godot
  releases.
- Chronos and Lumina stay a GDExtension that also works in stock Godot.
- The editor is supported on Linux only. Shipped games run on Linux and Windows only, so the build makes export
  templates for those two, with Windows cross-compiled using MinGW. No macOS, iOS, Android or web.
- Every feature checks GPU support at startup and falls back to stock Godot rendering when the GPU lacks it.

State on 2026-11-20:

- Engine patches (`engine/patches/`): 0001 indirect-count draws, 0002 mesh and task shader stages, 0003 indirect mesh
  draws, 0004 the scene-renderer hook and the Track B capability check, 0005 nonuniform sampled-image indexing,
  0006 ray queries (VK_KHR_ray_query, TLAS instances without a hit shader binding table range, and a fix for a
  second build of a TLAS in one frame overwriting the first build's instances), 0007 the Forward+ hooks Track B
  draws through (a subclass claims main-view surfaces out of the colour pass and draws them in two calls, one after
  the depth pre-pass and one after the opaque pass), 0008 a faster TLAS build on Vulkan (each instance written
  whole instead of field by field into mapped memory, and each BLAS's address looked up once, so 10,000 instances
  take 0.15 ms instead of 3.5), 0009 Track B meshlets in the mesh (an optional block of baked meshlet data in each
  saved surface, format 2 with every meshlet's LOD bounds and error, which stock Godot ignores, checked on load and,
  while Track B is active, uploaded by mesh storage into scene-wide buffers on the render thread; a game with Track B
  off drops it on load; the scene importer records the format in each import's metadata and calls an import in an
  older format invalid, so the editor re-imports those scenes the first time it opens a project on a new engine),
  0010 deformed surfaces
  for extensions (`RenderingServer.instance_get_deformed_surface_buffer` and `_version`: on the render thread, the
  buffer Godot's skinning and blend-shape pass last wrote one surface of a mesh instance into, and the frame it did),
  0011 a RenderingDevice barrier fix (a buffer read one way after it was read another way in the same frame now waits
  for that frame's last write, where the barrier used to carry the earlier read's access without its stages, which the
  validation layer rejects), 0012 what Track B's renderer reads to pick its surfaces (each BaseMaterial3D publishes
  which of its shader's features Track B can draw as a material parameter, and mesh storage says where a surface's
  meshlets sit in the scene-wide buffers and hands over the buffers), 0013 Godot's bundled meshoptimizer updated from
  1.1.1 to 1.3, the same version as the GDExtension's submodule, which Track B's cluster LOD builder needs
  (`meshopt_SimplifyErrorClamped` and `meshopt_SimplifyPreserveFolds`). Godot's own LOD and shadow-mesh generation
  use it too, so meshes imported with Godot LODs can come out slightly different from stock 4.7.2's.
- Lumina's scene mirror (`LuminaSceneMirror`, in the GDExtension) keeps the main viewport's MeshInstance3D meshes in a
  TLAS, one BLAS per mesh, with each material's albedo colour and texture, UV transform, vertex colours, alpha
  scissor and cull mode. The Ray-Traced Albedo debug view sends one camera ray per pixel through it, and
  `tests/engine/run_scene_mirror.sh` checks that view against Godot's unshaded one, before and after the scene
  changes and after the mirror releases and starts again. It also holds the lights that light GI (directional, omni
  and spot) and each material's emission and cull mode, and Lumina's world cache traces it (above). MultiMesh
  instances are in it too, each a TLAS instance of its own with its instance colour, and skinned and blend-shape
  meshes in the pose Godot last drew them in (0010; the 2026-11-28 entry above). Not mirrored yet: CSG, particles,
  ImmediateMesh and other Mesh types that are neither ArrayMesh nor PrimitiveMesh, MultiMeshes with 2D transforms,
  AreaLight3D, and lights in physical units. The BLASes aren't indexed, because stock 4.7.2's `blas_create` checks an
  index buffer's largest index, which it records only in debug builds and only for a buffer created with its data, so
  every indexed BLAS fails in a release export.
- The module (`engine/modules/prism_rp`) builds the cluster LOD builder from `addons/prism_rp/src/meshlet` on Godot's
  own meshoptimizer (1.3, from patch 0013), and embeds the Track B shaders from `addons/prism_rp/shaders` (includes
  inlined by `embed_shaders.py`). In the editor, a scene import plugin bakes 0009's data, each surface's cluster LOD
  hierarchy, into every triangle surface that isn't skinned or blend-shaped, behind the import option
  `track_b/meshlets` (on by default). A file of several meshes imported as one ArrayMesh loses them, because Godot
  merges the meshes afterwards.
  `tests/engine/run_meshlet_import.sh` checks the data against PrismMeshletBuilder's in the editor and in a release
  export, checks the upload buffers through frees and reuse, and checks that stock 4.7.2 runs and opens the project.
  On a GPU with the mesh path and nonuniform indexing, the scene-renderer factory returns `PrismSceneRenderer`, the
  Forward+ subclass behind 0007's hooks: dormant on Auto, active with the command-line switch `--prism-trackb=force`
  for single-view renders without MSAA whose camera isn't mirrored. Dormant, it renders like stock, which
  `tests/engine/run_track_b.sh` checks against a frame with Track B off. Active, it owns every surface of a plain
  MeshInstance3D that has baked meshlets and its own opaque or alpha-scissor BaseMaterial3D within what
  `GpuPbrMaterial` holds: albedo, roughness and metallic factors, an albedo, normal and emission texture, and
  occlusion, roughness and metallic in the R, G and B of one texture (an ORMMaterial3D, or glTF's packing in a
  StandardMaterial3D). It packs a `GpuInstance` per owned surface and a `GpuPbrMaterial` per material, with their
  textures in the 256 slots, rebuilt every render. Forward+ keeps everything else: MultiMesh, skinned, blend-shape and
  lightmapped instances, material overlays and next passes, ShaderMaterials, a UV1 scale or offset, a specular other
  than 0.5, an emission texture added rather than multiplied, a separate occlusion texture or occlusion on direct
  light, and any material whose textures don't fit in the slots left. `tests/engine/run_track_b_scene.sh` checks the
  ownership against Forward+'s object count and the packed bytes against `tests/shader_harness/track_b.py`, through
  the `--prism-trackb-dump=<dir>` debug mode. After Forward+'s depth pre-pass, `PrismTrackBRaster` culls every owned
  meshlet against last frame's Hi-Z pyramid, draws the survivors with mesh shaders into a visibility buffer and
  Forward+'s own depth, rebuilds the pyramid, culls what it held back against this frame's, draws those, and rebuilds
  it again for the next frame. `PrismTrackBShade` then sorts the drawn pixels into 8x8 tiles by material and writes
  Forward+'s normal_roughness for them, in Godot's own encoding, so SSAO, SSIL, SSR and Lumina see the surfaces.
  After the opaque pass it writes their colour and velocity. The colour is a placeholder until Gate 4's lighting: the
  first directional light through Godot's Burley and Schlick-GGX terms without shadows, a flat ambient, emission,
  and Forward+'s fog and volumetric fog (not aerial perspective). `--prism-trackb-view=instances`, `meshlets` or `lod` paints
  the owned surfaces by instance, meshlet or LOD level instead. Track B leaves a view to Forward+ when its buffers can't be
  written from compute shaders, and under FSR2 or MetalFX, which take velocity only from what moved.
  `tests/engine/run_track_b_raster.sh` checks the visibility buffer pixel by pixel against Forward+ drawing the same
  scene, the depth against Forward+'s for the same surfaces, that a sphere behind a wall gets no meshlet drawn, and
  both debug views. `tests/engine/run_track_b_shade.sh` checks normal_roughness and velocity against Forward+'s for
  a lit, fogged scene with TAA, a normal map, a roughness texture, a turning mirrored instance and a mirrored
  two-sided one, and that every covered pixel is resolved and shaded exactly once. On lavapipe the normals agree
  within 0.03 degrees at the 99th percentile and 3.7 at worst, on a silhouette, the roughness to a byte on all but 4
  of 4,931 pixels, and the velocity within a thousandth of a pixel; the check's limits are looser.
  Track B takes its surfaces out of the colour pass only, so Godot's shadow passes still draw them and they cast
  Forward+'s shadows. `tests/engine/run_track_b_shadows.sh` holds that: under a directional, an omni and a spot light,
  the floor and wall Forward+ draws come out byte-identical whether Forward+ or Track B draws the sphere and the
  alpha-scissor plane that shadow them, and each caster's shadow is there. With Track B also claiming surfaces in the
  shadow passes, the shadows vanish and the check fails for all three lights. Track B's own surfaces aren't shadowed
  yet: its placeholder lighting has no shadows until Gate 4.
  Benchmark scene `06_meshlet_stress` is Gate 3's scene: a colonnade down a valley of boulders and rocks with a band
  of alpha-scissor bushes, 232 instances of five dense meshes and 16.85M triangles at the gate viewpoint, the
  scene's first frame. `tools/make_meshlet_stress.py` writes the meshes (757,664 triangles, 20 MB, the same meshes
  on every run) and isn't committed; they're imported without LODs, since Track B always draws full detail.
  `tests/check_meshlet_stress.py` checks a Track B dump against the scene's mesh table: on the 4060 Ti, Track B owns
  all 232 instances and is submitted 16,852,928 triangles in 186,890 meshlets, of which last frame's depth holds
  back about 68,000 in the first phase. `run_vulkan_qa.sh` boots the scene with one instance of each mesh
  (`--prism-stress-scale=0.005`), and the custom editor's QA job checks Track B owns it at that scale.
  Timed on the 4060 Ti at Tier 2's internal 1920x1080 (fullscreen, `--prism-render-scale=1.0`, vsync off), the scene
  runs at about 109 FPS with Track B and Lumina off, against 81 with Forward+, and under 40 with Lumina on either way:
  `lumina_ws_update` takes about 12 ms here. Track B's culling, raster and Hi-Z take about 1.3 ms, twice Gate 3's
  0.65 ms, nearly all of it the first phase's raster (1.16 ms, from 1.25 ms before the mesh shader dropped
  triangles that cover no pixel centre). The first phase draws about 75,600 meshlets (57,900 opaque, 17,700
  alpha-tested) and holds back about 68,000 behind last frame's depth; the rest fail the frustum or cone tests. With
  the mesh shader cut down, launching those meshlets and reading them costs 0.2 ms, and transforming and emitting
  their vertices 0.7 ms, before a triangle is rasterized: about 15 µs per thousand meshlets drawn, so 0.65 ms holds
  roughly 29,000 at the gate's other costs.
- Cluster LOD for Track B, step 2 of 7 (Gate 3 can't be met at full detail): `build_cluster_lod`
  (`addons/prism_rp/src/meshlet/cluster_lod_builder.cpp`, on meshoptimizer's `clusterlod.h`, vendored unchanged in
  `addons/prism_rp/thirdparty/clusterlod`) builds each mesh's LOD hierarchy: LOD0 is the mesh, then groups of about
  16 neighbouring meshlets are merged and simplified with their shared borders locked, level after level. Every
  meshlet keeps the bounds and error of its own level and of the coarser one that replaces it, so a renderer can draw
  exactly one crack-free cut from any viewpoint. UV seams and hard normal edges are kept, so a fully faceted mesh gets
  no coarser levels (its every vertex is a hard edge). Normal changes count in a level's error (weight 1.0, set by
  step 6).
  Sloppy simplification is off, so a group that won't simplify keeps its triangles. clusterlod drops such a group
  from the levels above and stops locking its border, so the builder locks it through `vertex_lock`: without that,
  a mesh whose seams stop some groups early cracks in about half its cuts. Alpha-tested surfaces will get LOD0 only,
  because simplifying cards thins foliage. `tests/unit/test_cluster_lod.py` checks LOD0 is exactly the input, the
  limits, that bounds and errors only grow toward the root, that at most 0.01% of triangles fold over, that the backface
  cones face out, and that cuts from 200 random cameras at three thresholds are watertight, on a rock, a seamed cube
  and a rock whose cap stops simplifying at LOD0. On that last one, a seam on every cap edge, meshoptimizer's
  simplifier folds about 0.025% of triangles, with or without the border locks and under every simplifier option
  tried. Each fold is within its level's error, and some pair with a neighbour into a closed fin, so that mesh's cuts
  are checked for cracks and overlap, not for manifold edges, and its folds are capped at 0.25%. Step 6's image check
  doesn't single folds out. Nothing uses the builder yet. On the stress scene's meshes
  (1.4 s to build all five), the cut at 1 pixel from the gate camera holds 29,967 meshlets and 1.53M triangles before
  culling, against 186,638 meshlets at full detail, and 40,004 at half a pixel. The bushes, kept at LOD0, are 18,750
  of those 29,967.
- Cluster LOD, step 3 of 7: the import plugin bakes each surface's hierarchy into 0009's format 2: the header gains the
  full-detail meshlet count, and every meshlet a 48-byte record of its own level's and its parent's bounding sphere and
  error, kept in a second buffer that shares the meshlet pool's ranges. Mesh storage checks the records on load (finite,
  errors that only grow toward the root, full detail first and then by depth) and drops data that fails. Track B
  still draws only the full-detail meshlets; culling picks the level in step 4. A surface whose material isn't fully
  opaque keeps full detail only, judged from its material at import, so a MeshInstance3D that later sets an
  alpha-scissor material on an opaque surface gets coarser levels it shouldn't. Second UV seams are kept like the
  first's. Importing the stress meshes takes 6.1 s and 0.94 GB at peak, and the imported scene is 34 MB. At full
  detail the new meshlets cull as the old builder's did: at the gate viewpoint the first phase draws 75,595 against
  75,393, though clusterlod doesn't weigh normal cones. Data baked before format 2 is dropped on load, and the editor
  re-imports such scenes the first time it opens the project: patch 0009 has the scene importer write
  `metadata={"prism_track_b": 2}` into each scene's .import file and change its settings string with the format,
  which makes Godot's first scan check every scene. Stock 4.7.2 ignores the metadata. The stress meshes' bush carries
  a glTF alpha-mask material, as real foliage would, so its import keeps full detail.
- Cluster LOD, step 4 of 7: Track B draws the cut. Every meshlet of every level is a culling candidate, and the first
  phase keeps those whose own level's error projects to at most Godot's LOD threshold (`Viewport.mesh_lod_threshold`,
  1 pixel by default, measured in internal pixels as Forward+'s mesh LOD measures it) and whose parent's projects to
  more. `--prism-trackb-lod=off`
  and a threshold of 0 draw full detail. `tests/shader_harness` checks that each LOD chain draws exactly one level at
  600 distances and scales, a rule off by 2% included; `tests/engine/run_track_b_lod.sh` draws a bumpy terrain and a
  sphere at a coarse threshold and checks the cut mixes levels, leaves no hole and covers what full detail covers. At
  the gate viewpoint on the 4060 Ti, culling, raster and Hi-Z take 0.84 ms against 1.38 at full detail (117 FPS
  against 109, Lumina off), drawing 25,400 meshlets in the first phase against 75,600: 7,700 opaque, down from
  57,900, and 17,700 for the bushes, which keep full detail. Gate 3's 0.65 ms is still missed, by the bushes alone:
  the scene without them takes 0.30 ms, with opaque bushes 0.77 and with bushes a third the size 0.48, so their cost,
  about 0.53 ms, is two thirds the fill of 2,000 overlapping cards per bush and a third their geometry.
- Cluster LOD, step 5 of 7: `--prism-trackb-view=lod` paints each pixel by its meshlet's level.
- Cluster LOD, step 6 of 7: `tests/check_lod_quality.py` checks LOD against full detail at the gate viewpoint on a real
  GPU (`docs/GPU_TEST_PLAN.md`). Full detail moved by half a pixel scores a mean FLIP of 0.065 and a 99th percentile of
  0.45 there, with normals 37 to 52 degrees apart at p99, so the approved bar's absolute limits (p99 under 0.1, normals
  within 2 degrees) would measure aliasing. On 2026-12-03 the developer chose to measure p99 through Chronos TAA and to
  hold normals to the half-pixel shift's. Through TAA the builder's normal weight of 0.5 gave p99 0.120 at 25,700
  first-phase meshlets; 1.0 gives 0.091 at 28,700, cheaper than halving the threshold (0.084 at 30,000), so the builder
  now weighs normals 1.0. Its raw mean FLIP is 0.010 against the shift's 0.065, its normals 17 to 20 degrees apart
  against the shift's 37 to 52, the bushes' coverage moves 0.001%, and a dolly shows no added flicker. The weight
  change bumps `TrackBDataHeader::BUILDER_REVISION` to 2, which 0009's scene importer records next to the format as
  `prism_track_b_builder`, so the editor re-imports scenes baked by the old builder. Folds come with every weight:
  0.002 to 0.06% of a mesh's triangles, so the manifold rock's test now allows 0.01% instead of none. The extra 3,000
  meshlets cost about 0.045 ms against Gate 3's 0.65, which the bushes already miss.
- Cluster LOD, step 7 of 7: the first culling phase takes the candidates in chunks of up to 64 meshlets of one
  instance, a workgroup each, so the CPU writes about 6,000 pairs per frame at the gate viewpoint instead of a pair
  per meshlet (380,000, about 3 MB). On the 4060 Ti the frame rate there rises from 121 to 125 FPS (Lumina off), the
  culling draws the same meshlets, and culling, raster and Hi-Z still take 0.87 ms. A GPU pass that listed the chunks
  instead was tried and dropped: Godot's scene cull has already frustum-culled the instances Track B gets, so it
  culled nothing, and its atomic append shuffled the instance order, which made the raster 0.03 ms slower.
- CI (`.github/workflows/engine.yml`) builds the Linux editor and four templates, and runs the lavapipe tests for each
  patch, for the material shading dispatch and for the benchmark scenes, which it boots with Track B off, on Auto and
  forced on.
- Releases: pushing a tag `engine-v...` runs `.github/workflows/engine-release.yml`, which builds the editor and the
  templates from scratch (no SCons cache) and attaches `prism-godot-<release>-linux-editor.tar.gz` and
  `prism-godot-<release>-templates.tpz`. `docs/USING.md` section 4 tells users how to install them. No release has
  been cut yet, and the workflow has not run on GitHub.

## Not in this plan, and why

- **Track B host code:** a GDExtension can't replace Godot's opaque pass, and Godot (up to 4.8 beta) has no mesh
  shaders and no indirect-count draws. It waits on the custom Godot build above.
- **Cluster LOD, software rasterizer, FSR / XeSS / DLSS backends:** cluster LOD is useful once Track B renders
  meshlets. The software rasterizer is blocked on stock Godot, which has no 64-bit image atomics. The compositor has
  no hook after upscaling, so the backends can't upscale.

## Godot 4.5 → 4.8: what changed for Prism RP

Diffed from the API dumps `godot-cpp` ships for each version.

| Version | Relevant changes |
| :--- | :--- |
| 4.5 | 32-bit image atomics feature flag, MetalFX upscalers, SMAA |
| 4.6 | Dynamic-offset uniform / storage buffers, depth-resolve attachments; reported motion-vector changes |
| 4.7 | Ray tracing (BLAS/TLAS, ray-tracing pipelines, `SUPPORTS_RAY_QUERY`, acceleration-structure uniforms); HDR output (`Window.hdr_output_requested`, `get_output_max_linear_value()`, per-window luminance) |
| 4.8 beta | Godot meshes' vertex and index buffers exposed as raw GPU buffers, optionally as storage buffers |

Unchanged from 4.4 through 4.8: the compositor API (five callback points, the last before Godot's TAA, upscaling and
tonemapping), and the absence of mesh / task shader stages and indirect-count draws.
