# Oh My God, There's No Matrix in the VRAM! Rewriting Video Byte-Stream Preprocessing in 10 Lines of `rfft`

> **TL;DR**: Many vision-language models decode compressed video bitstreams into bulky RGB frames before slicing them back into patches, even though deterministic decompression introduces zero new information. Feeding codec block statistics straight into a model's hidden layer is the natural co-design path—yet translating its cosine projection formula literally into an $(H, N)$ matrix multiply burns hundreds of MiB of VRAM and spends most of FP32's significant digits counting full turns, pushing error to $10^{-1}$. Unpacking the cosine basis on the unit circle lets 10 lines of 1D `rfft` delete the matrix entirely, cutting memory by 565× while improving accuracy by three orders of magnitude.

If you step back and look at how most multimodal video models (VLMs) ingest video today, the first stage is surprisingly roundabout. You start with an H.264 or HEVC bitstream that already contains motion vectors, block partitions, and prediction residuals—and then decode it into uncompressed RGB frames tens of times larger in memory, only to chop those RGB pixels back into patches so a neural network can rediscover what moved and where the edges were.

By basic information theory, deterministically decompressing a bitstream into RGB pixels **introduces zero new information**. Motion structure, texture complexity, and residual energy were already sitting explicitly in the codec's macroblock metadata. Why not skip RGB reconstruction and let the model read the bitstream structure directly?

To teach how to build that kind of hardware-decoder (**NVDEC**) co-designed model on pLLM, we included a compact reference workload (`VideoWorkload`). Although the workload itself is pedagogical, the input pattern it demonstrates applies across a broad family of native video-stream architectures: **extract variable-resolution block maps from the bitstream, project them into a fixed-width vector of size $H$, and inject that vector into the neural network's hidden state for downstream reasoning.** Optimizing that projection step is therefore useful well beyond a single toy model.

---

## 0. Where the Problem Starts: Four Textbook Lines, Two Unpleasant Numbers

In `VideoWorkload`, the front end reads four $G \times G$ block-statistics maps per frame: quantization parameter `qp`, `residual_energy`, `motion_magnitude`, and `segmentation`, flattening them into a 1D real array `signal` of length $N = 4 G^2$.

Here we hit an immediate shape mismatch: video resolution varies (changing $G = 8$ to $G = 64$ changes $N$ from $256$ to $16{,}384$), whereas the language model's hidden width $H$ (say, `4096`) is fixed. You cannot wire a fixed `nn.Linear(N, H)` layer to an input whose length changes with resolution.

The classic parameter-free solution is to project `signal` onto $H$ smooth **cosine waves** (the Type-II Discrete Cosine Transform, or DCT-II—the same math used inside JPEG and H.264), capturing everything from coarse layout ($k = 1$) to fine local detail ($k = H$). Written straight from the textbook definition, it takes four lines of PyTorch:

```python
positions = torch.arange(n, dtype=torch.float32, device=device) + 0.5
frequencies = torch.arange(hidden_size, dtype=torch.float32, device=device) + 1
basis = torch.cos((pi / n) * frequencies[:, None] * positions[None, :])
delta = gain * torch.tanh((basis @ signal) / n**0.5)
```

Clean as it looks, scaling the grid to $G = 64$ ($N = 16{,}384$) and $H = 4{,}096$ turns up two rough numbers:

1. Temporary per-step VRAM hits **`256.0 MiB`** (`512.0 MiB` at $H = 8{,}192$), all spent holding the $(H, N)$ `basis` matrix.
2. Checked against a double-precision `float64` reference, this literal `float32` code has a max absolute error of **`0.146`**.

Now replace those four lines with 10 lines of 1D `torch.fft.rfft`, and compare their real memory footprints:

![To-scale area comparison: 256 MiB dense cosine matrix versus 0.453 MiB 1D rFFT workspace](../assets/14-no-matrix-fig0.svg)

Max error against `float64` drops from `0.146` to `5.14 × 10⁻⁵` (**2,837× more accurate**). At the same time, the `256.0 MiB` red block is gone, leaving only the `0.453 MiB` green speck on the right—the $(H, N)$ cosine matrix never existed in VRAM at all.

Watching the car cruise down the road as usual and glancing over to see nobody in the driver's seat brings back that bystander line from _Watch Dogs 2_: _"Oh my god, there's no driver in the car!"_

How did the matrix disappear, and why did deleting it make `float32` three thousand times more accurate? Assuming zero background in signal processing or FFTs, we can build every term and step visually in the spirit of 3Blue1Brown, pairing positive and negative examples along the way.

---

## 1. Forget the Formula First: What Does Multiplying by Cosine Actually Do?

Fourier and cosine transforms often feel opaque because textbooks start with summation symbols before explaining the physical question: **when you multiply a signal `x` point-by-point with a cosine wave and add up the results (`basis @ signal`), what are you actually measuring?**

### 1.1 Pointwise multiply-and-sum is just a pattern-matching ruler

Suppose our signal `x` (the solid cyan wave) goes up and down **2 times** across the frame. To test whether `x` contains a wave of speed $k$, we multiply `x` point-by-point against a test cosine wave (dashed gold) and sum all the products. Compare the negative and positive cases side by side:

![Pointwise multiply-and-sum contrast: on the left, mismatched test wave k=1 produces positive and negative bars that cancel to 0; on the right, matched test wave k=2 produces all positive bars summing to +6](../assets/14-rfft-0-dot.gif)

- **Left (Negative example — testing with a 1-cycle wave `k = 1`)**: Where the two waves have the same sign, the product is green (positive); where they have opposite signs, the product is red (negative). Half green and half red cancel out to **`+0.00`**.
- **Right (Positive example — testing with a 2-cycle wave `k = 2`)**: Peaks hit positive peaks (`(+) × (+) = +`), and troughs hit negative troughs (**`(-) × (-) = +` as well**). Every bar is green, adding up to **`+6.00`**.

Whenever signal-processing papers talk about **"detecting frequency component $k$,"** this single sum is all they mean: multiply by a test wave of speed $k$; mismatched speeds cancel toward zero, while matching speeds add up.

### 1.2 Why wrap onto a circle—and what are "center of mass" and "resonance"?

Testing with a single fixed cosine wave has one blind spot: if the wave inside the signal shifts slightly left or right (turning a cosine into a sine), multiplying by $\cos$ alone misses it. Fourier's fix is to **wrap the 1D signal around a 2D circle** (horizontal = $\cos$, vertical = $\sin$), where $k$ is simply **how many laps** the full signal winds around the circle.

Then we take the **average $(x, y)$ position** of all points on that wound curve—just like hanging weights around a wooden wheel and finding its **balance point** (often called the **center of mass**). Compare the mismatched and matched cases side by side:

![Wrapping a 2-peak signal onto a circle: at k=1 (1 lap) the two peaks land on opposite sides and cancel at 0; at k=2 (2 laps) both peaks stack on the right and pull the balance point outward](../assets/14-rfft-1-wind.gif)

Follow the two gold wave crests (`Peak 1` and `Peak 2`) from the start of the clip:

- **Left (Negative example — `k = 1`, winding 1 lap)**: `Peak 1` lands on the far right ($0^\circ$), while halfway through the array `Peak 2` lands on the far left ($180^\circ$). They pull in opposite directions, leaving the balance point stuck at `(-0.00, 0.00)`.
- **Right (Positive example — `k = 2`, winding 2 laps)**: `Peak 1` lands on the right; halfway through the array we finish one full lap, so `Peak 2` **lands on the exact same right side**. With every crest pulling the same way, the balance point shifts out to `(+0.17, 0.00)`.

That off-center pull when the winding count $k$ matches a wave inside the signal is all **"resonance"** means. And a **"complex Fourier coefficient $X[k]$"** is simply that 2D balance coordinate `(horizontal Re, vertical Im)` stored as one pair of numbers.

### 1.3 Clockwise vs. counter-clockwise is a vertical flip, so `rfft` skips half

Because every sample height $x[j]$ is an ordinary real number, what happens if we wind clockwise (`+k`) versus counter-clockwise (`-k`)?

![Comparing clockwise +k and counter-clockwise -k winding: the two circles are exact vertical mirrors with identical horizontal Re and negated vertical Im](../assets/14-rfft-2-mirror.gif)

Reversing the winding direction just flips the drawing top-to-bottom across the horizontal axis: **the green horizontal coordinate `Re` is identical, and the red vertical coordinate `Im` flips sign** (textbooks call `(x, +y)` and `(x, -y)` **complex conjugates**). Once you compute the first half of the frequencies, the second half contains zero new numbers—so `torch.fft.rfft` skips the second half entirely.

Why is it called a *Fast* Fourier Transform? A direct matrix multiply recomputes sums of $N$ terms from scratch for every row ($O(N^2)$ work), whereas FFT reuses partial sums of even- and odd-indexed elements across frequencies in a binary tournament tree (the Cooley-Tukey butterfly), cutting work to $O(N \log N)$.

Still, `rfft` gives us both horizontal `Re` and vertical `Im` at integer grid angles, whereas our video layer wants **only horizontal cosines** (`Im = 0`) at **half-integer sample positions $(j + 0.5)$**:

$$C[k] = \sum_{j=0}^{N-1} x[j]\, \cos\!\left(\frac{\pi k (j + 0.5)}{N}\right)$$

How do we cancel the vertical `Im` coordinate to zero and land on $(j + 0.5)$ at the same time? That brings us to Section 2.

---

## 2. Canceling the Vertical Part: Why `[x, x]` Breaks, `[x, flip(x)]` Tilts, and One Rotation Fixes Both

To make upward and downward pulls cancel on the circle, the natural idea is to double the array to length $2N$, pairing every sample on the bottom half with an equal twin on the top half. **How you order that second half** makes all the difference.

### 2.1 Why reverse into `flip(x)`—and why is it still tilted by half a step?

The first thing people try is repeating `[x, x]`; the right move is reversing the second copy into a mirror `[x, flip(x)]`. Watch the animation below test both side by side in sequence:

![First shows naive repeat x,x placing twins 180 degrees apart and wiping out odd k=1 to zero; then shows mirror x,flip(x) pairing top and bottom along an axis tilted by +pi/2N](../assets/14-dct-1-tilt.gif)

- **First half (Negative example — naive repeat `[x, x]`)**: Every red copy lands $180^\circ$ directly opposite its blue original. At odd frequencies like $k = 1$, they pull directly against each other and **wipe out our horizontal signal `horiz (Re)` to `0.00`** along with `Im`.
- **Second half (Mirror `[x, flip(x)]`)**: Reversing the second half puts blue `x0..x3` below and orange `x'0..x'3` above. Yet look at the `vert (Im)` bar on the right: it still sits at `+0.10` instead of zero. The dashed gold symmetry line shows why: `x0` sits at $0^\circ$ while its twin `x'0` sits at $+45^\circ$ ($\frac{2\pi}{2N}$), leaving the symmetry axis **tilted upward by half a step, $+\frac{\pi}{2N}$**.

### 2.2 Rotating clockwise by $-\frac{\pi}{2N}$ gives $(j + 0.5)$ for free

Once you see that $+\frac{\pi k}{2N}$ tilt, the fix is to rotate the 2D balance coordinate clockwise by $\phi_k = \frac{\pi k}{2N}$ to level the axis onto the horizontal line:

![Rotating clockwise by -pi/2N levels the symmetry axis onto horizontal Re, vertically aligns every twin pair so Im cancels to 0.000, and lands every sample on half-integer angles](../assets/14-dct-2-snap.gif)

As the gold dashed axis levels onto the green horizontal line, two things happen together:

1. Every blue and orange twin stacks vertically (the four green dotted lines), canceling `vert (Im)` to **`0.000`**.
2. Every point shifts back by half a step from integer grid positions $j$ onto $\pm\frac{\pi k (j + 0.5)}{N}$—**showing that the $(j + 0.5)$ offset in DCT-II is simply the geometric result of straightening a half-step mirror tilt.**

Taking the horizontal component of `(Re, Im)` rotated clockwise by $\phi_k$ and dividing by 2 (for the two copies of `x`) is standard 2D rotation:

$$C[k] = \frac{1}{2}\left(\operatorname{Re}(X[k])\cos\frac{\pi k}{2N} + \operatorname{Im}(X[k])\sin\frac{\pi k}{2N}\right)$$

Note one quiet bonus: because `rfft` only emits $k \in [0, N]$, every rotation angle $\phi_k = \frac{\pi k}{2N}$ stays **under $90^\circ$ (inside Quadrant I, $[0, \frac{\pi}{2}]$)**. Section 4 shows why that saves our numerical precision.

First, though, what happens when the block grid is small ($G = 8 \Rightarrow N = 256$) while the model's hidden width is $H = 4{,}096$? Where do frequencies $k = 257 \dots 4{,}096$ come from without zero-padding the array to 16× its size?

---

## 3. When $H > N$: Why Fast Waves Fold onto Slow Waves (Positive vs. Negative Check)

No zero-padding is needed: every frequency above $N$ is already sitting inside our `[0, N]` table up to a sign flip.

That sounds suspicious at first: **a fast wave oscillating 10 times ($k = 10$) and a slow wave oscillating 2 times ($k = 2$) look completely different as curves—how could one replace the other?**

### 3.1 Positive vs. negative check: they match *only* on half-integers

The catch is that our discrete signal **only evaluates the wave at the half-integers `0.5, 1.5, ..., N - 0.5`**; whatever a continuous curve does *between* those points never enters the sum. Using $N = 6$, the animation below compares `k = 10` against `-C[2]` first **on the half-integer grid (`j + 0.5`, positive)** and then **off the grid (`j + 0.18`, negative)**:

![Positive vs negative folding check: at half-integers j+0.5, fast wave k=10 hits exact -C2 at all 6 samples; shifted off-grid to j+0.18, the two waves immediately diverge](../assets/14-fold-1-first.gif)

- **Positive (`✓ HALF-GRID` at `j + 0.5`)**: Even though the cyan `k = 10` curve wiggles rapidly in between, at all 6 gold half-integer sample points it lands **dead-on** the dashed `-C[2]` curve (`diff = 0`).
- **Negative (`✕ OFF-GRID` at `j + 0.18`)**: Nudge the sample positions off half-integers to `j + 0.18`, and the cyan dots and red `✕` marks immediately split apart.

Because our dot product touches *only* `j + 0.5`, frequency `2N - r` is indistinguishable from `-C[r]`.

### 3.2 Crossing $2N$: completing the $4N$ sign cycle and the 10-line code

What happens past $2N = 12$, across `[2N, 4N]`? Watch `k` sweep from `14` to `22`:

![Sweeping k from 14 to 22: adding 2N flips the sign once to -C2, while reflecting inside 3N..4N flips twice back to +C2](../assets/14-fold-2-period.gif)

Adding $2N$ to $k$ advances the angle at every half-integer $(j + 0.5)$ by $\frac{\pi}{N} \cdot 2N \cdot (j + 0.5) = 2\pi j + \pi$: full turns $2\pi j$ do nothing, and the extra $\pi$ ($180^\circ$) flips the cosine's sign once. So `[2N, 3N]` gives `-C[r]`, while `[3N, 4N]` flips once for crossing $2N$ and a second time for reflecting past $N$—canceling back to `+C[r]`.

Putting Sections 1–3 together yields all 10 lines of `VideoWorkload.encode`—pure 1D tensors, static shapes, no 2D matrix, CUDA-Graph ready:

```python
n = signal.numel()
spectrum = torch.fft.rfft(torch.cat((signal, signal.flip(0))))
phase = torch.arange(n + 1, dtype=signal.dtype, device=signal.device) * (pi / (2 * n))
coefficients = (spectrum.real * phase.cos() + spectrum.imag * phase.sin()) * 0.5

k = torch.arange(1, hidden_size + 1, device=signal.device)
r = k % (2 * n)
folded = torch.minimum(r, 2 * n - r)
negative = ((k // (2 * n)) % 2 == 1) ^ (r > n)
projection = coefficients.index_select(0, folded)
delta = gain * torch.tanh(torch.where(negative, -projection, projection) / n**0.5)
```

That settles why VRAM drops 565×. Now for the second puzzle from Section 0: **if both snippets compute the exact same mathematical formula, why did deleting the matrix make `float32` three thousand times more accurate?**

---

## 4. Why Deleting the Matrix Is 3,000× More Accurate: The Significant-Digit Budget

You do not need IEEE-754 bit layouts to see why `0.146` happened—a **calculator with only 7 significant digits** shows the whole mechanism.

Suppose your calculator has 7 digit slots to store "how many laps the needle spun around the circle" before calling `cos()`. Whole laps do nothing to `cos()` (`0.25` laps and `10000.25` laps stop at the exact same spot); **only the fractional part after the decimal point matters**:

- For `0.1234567` laps, all 7 digits describe where on the circle the needle lands.
- For `12345.67` laps, the first 5 digits are spent recording `12345` useless full spins, leaving only **2 digits (`.67`)** for the actual angle—turning a fine protractor into a coarse ruler that jumps in steps of `0.01` laps.

In `float32`, every number has **23 binary significant-digit slots** (called **mantissa bits**), and the step size between two adjacent representable numbers at a given scale is called **1 ULP** (*Unit in the Last Place*).

### 4.1 Low frequencies look fine; mid frequencies begin losing slots

Writing `cos((pi/N) * k * (j + 0.5))` feeds raw, unreduced angles straight into `float32`. Compare `k = 1` and `k = 256`:

![At k=1 both dials keep all 23 mantissa bits; at k=256 (128 turns) direct cos loses 9 bits to full turns, leaving 14 bits](../assets/14-ulp-1-low-mid.gif)

- **`k = 1` (`0.5 turns`)**: Both sides keep all `23/23 bit`, which is why a tiny `N = 16` unit test never catches any error in direct `cos`.
- **`k = 256` (`128 turns`)**: Recording 128 whole spins eats `9b turns` in red on the left, leaving `14/23 bit` for the fractional angle and bringing discrete ticks into view.

### 4.2 At realistic width `k = 8192`: only 8 bits remain, and the needle jumps

At `k = 8192` ($j = 4095$), the raw angle reaches $\theta \approx 25{,}733\text{ rad}$ (**4,095 full turns**, inside $[2^{14}, 2^{15})$). Fifteen of the 23 binary slots go to counting whole turns, degrading the tick spacing (1 ULP) to:

$$\text{ULP}(25{,}733) = 2^{14 - 23} = 2^{-9} \approx 0.00195\text{ rad} \approx 0.11^\circ$$

Watch both dials at `k = 8192`:

![At k=8192 (4095 turns), direct cos wastes 15 bits leaving 8 bits and coarse needle jumps, while rfft stays in Quadrant I with all 23 bits](../assets/14-ulp-2-high.gif)

With only `8/23 bit` left on the left dial, the red needle visibly jumps between coarse ticks. Adding up $N = 4{,}096$ noisy terms scales random error by $\sqrt{4096} = 64$, giving $0.002 \times 64 / \sqrt{2} \approx 0.09$—right next to our measured `0.113`.

On the right, `rfft` avoids both sources of drift:

- **Zero bits wasted on full turns**: Every explicit `phase` angle stays below $90^\circ$ (`0 turns`, all `23/23 bit` active), and high frequencies strip full turns using exact integer modulo `k % (2 * n)` *before* touching floating point.
- **Pairwise tree summation**: Matrix multiplication adds $N$ numbers sequentially into one running total ($O(N)$ rounding growth), whereas FFT's butterfly tree adds numbers in balanced pairs across $\log_2(2N)$ levels ($O(\log N)$ rounding growth).

---

## 5. Measurements and a 20-Line Repro Script

Comparing native `float32` implementations against `float64` reference values across grid sizes confirms both savings:

![Measured log-scale VRAM bars and G=32 full-spectrum FP64 error curves](../assets/14-no-matrix-fig5.svg)

| Grid $G$ | Length $N$ | Hidden $H$ | Direct `cos` Max Err | Mirrored `rfft` Max Err | Accuracy Gain | Dense Matrix | `rfft` Buffer | VRAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `8` | `256` | `4096` | `1.59 × 10⁻²` | **`3.90 × 10⁻⁶`** | **4,073×** | `4.0 MiB` | `0.022 MiB` | **182×** |
| `16` | `1,024` | `4096` | `2.99 × 10⁻²` | **`9.28 × 10⁻⁶`** | **3,219×** | `16.0 MiB` | `0.043 MiB` | **372×** |
| `32` | `4,096` | `4096` | `6.83 × 10⁻²` | **`3.18 × 10⁻⁵`** | **2,148×** | `64.0 MiB` | `0.125 MiB` | **512×** |
| `64` | `16,384` | `4096` | `1.46 × 10⁻¹` | **`5.14 × 10⁻⁵`** | **2,837×** | `256.0 MiB` | `0.453 MiB` | **565×** |

Notice how the green curve on the right is symmetric across `N = 4096` (`1.746 × 10⁻⁵` in both `k ∈ [1..1024]` and `k ∈ [7169..8192]`), matching Section 3's integer folding and reaching **6,490×** lower error at the top end. Paste these 20 standalone lines into Python to verify:

```python
import math, torch

torch.manual_seed(42)
n, h = 4 * 32 * 32, 8192
x64 = torch.randn(n, dtype=torch.float64)
x32 = x64.float()

pos64, freq64 = torch.arange(n, dtype=torch.float64) + 0.5, torch.arange(h, dtype=torch.float64) + 1
ref64 = torch.cos((math.pi / n) * freq64[:, None] * pos64[None, :]) @ x64

pos32, freq32 = torch.arange(n, dtype=torch.float32) + 0.5, torch.arange(h, dtype=torch.float32) + 1
dense32 = torch.cos((math.pi / n) * freq32[:, None] * pos32[None, :]) @ x32

spec = torch.fft.rfft(torch.cat((x32, x32.flip(0))))
phase = torch.arange(n + 1, dtype=torch.float32) * (math.pi / (2 * n))
coeffs = (spec.real * phase.cos() + spec.imag * phase.sin()) * 0.5
k = torch.arange(1, h + 1)
r = k % (2 * n)
proj = coeffs.index_select(0, torch.minimum(r, 2 * n - r))
rfft32 = torch.where(((k // (2 * n)) % 2 == 1) ^ (r > n), -proj, proj)

print("dense max err:", (dense32.double() - ref64).abs().max().item())
print("rfft  max err:", (rfft32.double() - ref64).abs().max().item())
```

Returning to where we started: skipping redundant RGB decompression so a model can read codec bitstreams directly is all about not paying for work that adds zero information. Materializing a several-hundred-megabyte cosine matrix at the injection boundary—and losing two-thirds of your `float32` precision along the way—would undo half the point. Stepping back to look at the unit circle deletes the matrix that never needed to exist, keeping the bitstream path lean from decoder to hidden state.

---

### Codebase Map

Corresponding reference implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) (`v0.6.0`):

- **Mirrored `2N`-point `rfft` projection & bitstream block-feature example**: `pllm/workloads/video.py` (`VideoWorkload.encode`, `frame_features`)
- **Streaming video session tests**: `test/gpu/features/test_video_session.py`
