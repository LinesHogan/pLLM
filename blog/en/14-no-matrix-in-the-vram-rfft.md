# Oh My God, There's No Matrix in the VRAM! Rewriting Video Byte-Stream Preprocessing in 10 Lines of `rfft`

> **TL;DR**: Translating a mathematical definition straight into a matrix multiply is a common "definition-as-algorithm" trap. Materializing an $(H, N)$ cosine basis in video byte-stream preprocessing uses hundreds of MiB of temporary VRAM and spends most of FP32's 23 mantissa bits counting full revolutions, pushing max error to $10^{-1}$. Using the cosine basis's even symmetry and frequency folding on the unit circle lets us delete the 2D matrix entirely. Ten lines of 1D `rfft` cut VRAM by 565× and improve accuracy by three orders of magnitude.

In a Video Byte-Stream Native Model, the front end extracts four $G \times G$ block-statistics maps directly from the compressed bitstream: quantization parameter `qp`, `residual_energy`, `motion_magnitude`, and `segmentation`. It flattens them into a real 1D signal $x$ of length $N = 4 G^2$ and projects $x$ into hidden dimension $H$ with a fixed Type-II cosine basis:

```python
positions = torch.arange(n, dtype=torch.float32, device=device) + 0.5
frequencies = torch.arange(hidden_size, dtype=torch.float32, device=device) + 1
basis = torch.cos((pi / n) * frequencies[:, None] * positions[None, :])
delta = gain * torch.tanh((basis @ signal) / n**0.5)
```

Written straight from the formula, these four lines look harmless. Unfortunately, once you scale the grid to $G = 64$ ($N = 16,384$) and set $H = 4,096$, two numbers stand out:

1. Temporary per-step VRAM reaches **`256.0 MiB`** (`512.0 MiB` at $H = 8,192$).
2. Checked against a `float64` reference, this literal FP32 implementation has a max absolute error of **`0.146`**.

Replace those four lines with 10 lines of 1D `torch.fft.rfft`, then compare their actual VRAM footprints side by side:

![To-scale area comparison: 256 MiB dense cosine matrix versus 0.453 MiB 1D rFFT workspace](../assets/14-no-matrix-fig0.svg)

The result is counterintuitive. Max error against `float64` drops from `0.146` to `5.14 × 10⁻⁵` (**2,837× more accurate**). Meanwhile, the `256.0 MiB` red block disappears, leaving only the `0.453 MiB` green dot on the right—the $(H, N)$ cosine matrix is never materialized in VRAM.

Watching the car move down the road as usual and looking over to find an empty driver's seat makes it hard not to recall that bystander in _Watch Dogs 2_: _"Oh my god, there's no driver in the car!"_

To understand both pieces—how the matrix disappears and why deleting it improves precision by three orders of magnitude—we do not need a wall of trig identities. Borrowing 3Blue1Brown's unit-circle picture, we can take it one small step at a time, starting from a plain 1D wave.

---

## 1. From a 1D Wave to the Unit Circle: Why `rfft` Computes Only Half

We start with `rfft` itself: what does it compute, and why does it skip half of the spectrum?

### 1.1 Wrapping a 1D wave around the circle to catch a frequency

Look at the short animation below. We begin with a plain real curve $x[j] \in \mathbb{R}$ containing a 2-cycle cosine component. Following 3Blue1Brown's visual picture, we wind the curve around the complex unit circle at frequency $k$ (each sample's height sets its radius) and take its center of mass (COM), which is the complex coefficient $X[k]$:

![1D real signal wrapping onto the unit circle and sweeping k to resonance at k=2.00](../assets/14-rfft-1-wind.gif)

When $k$ does not match a frequency in the signal (such as $k = 1$), the points spread around the origin and the COM stays near zero. Sweep $k$ to **`2.00`**, and the peaks align on one side so the COM vector extends outward in green.

### 1.2 Winding `+k` vs. `-k` is just a vertical flip

Now compare winding the same real signal clockwise (`+k`, left) against counter-clockwise (`-k`, right):

![Comparing +k clockwise and -k counter-clockwise winding of a real signal shows exact vertical mirror symmetry across Re](../assets/14-rfft-2-mirror.gif)

Because every sample $x[j]$ is real, reversing the winding direction flips the drawing vertically across the horizontal real axis `Re`: **the green real part `Re` is identical, and the red imaginary part `Im` changes sign**. Because the second half $X[M - k]$ is just the complex conjugate $\overline{X[k]}$ of the first half, `torch.fft.rfft` stops halfway and outputs only the first $M/2 + 1$ bins.

So far, however, we still have a complex DFT with both `Re` and `Im`. Our video front end wants a purely real Type-II cosine sum with a half-integer offset $(j + 0.5)$:

$$C[k] = \sum_{j=0}^{N-1} x[j]\, \cos\!\left(\frac{\pi k (j + 0.5)}{N}\right)$$

How do we cancel `Im` cleanly and produce that $(j + 0.5)$ offset at the same time? That is the next step.

---

## 2. Mirroring Plus a Half-Step Rotation: Exact DCT-II from `rfft`

To cancel `Im`, the natural idea is pairing: concatenate $x$ with its reversed copy `x.flip(0)` into a length-$2N$ symmetric sequence `[x, flip(x)]`, giving every point on the lower semicircle a mirror twin above it.

### 2.1 Mirroring alone leaves a half-step tilt

If you pass `[x, flip(x)]` straight into `rfft`, `Im` is **still not zero**. Watch the `Im` bar on the right:

![Unbalanced x0..x3 gives Im=-0.73; appending orange flip(x) makes the circle symmetric yet tilted by +pi/2N so Im remains non-zero](../assets/14-dct-1-tilt.gif)

With only `x0..x3`, all points sit on the lower half and `Im` is `-0.73`. Adding the orange mirror points `x'0..x'3` completes the circle, yet `Im` still reads `+0.10`. The dashed gold line shows why: `x0` sits at $0^\circ$ while its mirror twin `x'0` sits at $+45^\circ$ ($\frac{2\pi}{2N}$), tilting the symmetry axis by half a sample step, $+\frac{\pi}{2N}$.

### 2.2 Rotating clockwise by $-\frac{\pi}{2N}$ produces $(j + 0.5)$ directly

Once you see the $+\frac{\pi}{2N}$ tilt, the fix is one complex multiplication by $e^{-i\phi_k}$ ($\phi_k = \frac{\pi k}{2N}$) to rotate the circle clockwise onto the real axis:

![Rotating clockwise by -pi/2N aligns the symmetry axis onto Re, cancels Im to 0.000, and lands every pair at exact half-integer DCT-II angles](../assets/14-dct-2-snap.gif)

As the symmetry axis aligns with the green horizontal real axis, each blue point lands at $-\frac{\pi k (j + 0.5)}{N}$ and each orange twin lands at $+\frac{\pi k (j + 0.5)}{N}$. The $(j + 0.5)$ half-integer offset in the DCT-II formula comes directly from straightening that half-step tilt. Four vertical green lines pair the twins, their imaginary parts cancel to `0.000`, and dividing the doubled real projection by 2 gives $C[k]$ exactly:

$$C[k] = \frac{1}{2}\left(\operatorname{Re}(X[k])\cos\frac{\pi k}{2N} + \operatorname{Im}(X[k])\sin\frac{\pi k}{2N}\right)$$

Notice one quiet detail before moving on: because `rfft` outputs only $k \in [0, N]$, every angle $\phi_k = \frac{\pi k}{2N}$ passed to `cos` and `sin` stays inside Quadrant I, $[0, \frac{\pi}{2}]$. We will come back to that in Section 4.

First, though, there is a practical gap: we only have coefficients for $k \in [0, N]$. When the spatial grid is small ($G = 8 \Rightarrow N = 256$) and hidden width is $H = 4,096$, where do the frequencies above $N$ come from? Do we have to zero-pad up to $2H$ and run a much larger FFT?

---

## 3. When $H > N$: High-Frequency Folding on Half-Integer Samples

No zero-padding is needed. Because the samples sit at half-integers `0.5, 1.5, ..., N - 0.5`, every frequency above $N$ folds back onto `[0, N]` with an exact sign. Using $N = 6$ and base wave $k = 2$, we check the `[0, 4N]` ruler in two halves.

### 3.1 Crossing $N$: exact sign-inverted reflection

Start at the base wave `k = 2` (`+C[2]`) and sweep past $N = 6$ to `k = 2N - 2 = 10`:

![Sweeping from base wave k=2 past N to k=10 inverts all 6 half-integer sample points onto red dashed -C2](../assets/14-fold-1-first.gif)

At `k = 10`, even though the cyan continuous wave oscillates rapidly, all 6 gold sample points invert top-to-bottom compared with the faint grey `+C[2]` wave and land directly on the red dashed `-C[2]` curve. That unlocks the red `[N, 2N]` (`−`) band, folding `10` back to `2`.

### 3.2 Crossing $2N$: a second sign flip completes the $4N$ period

Now continue past $2N = 12$ from `k = 2N + 2 = 14` to `k = 4N - 2 = 22`:

![Sweeping from k=14 to k=22 shows adding 2N flips sign once and reflecting in 3N..4N cancels both flips back to +C2](../assets/14-fold-2-period.gif)

One line of arithmetic explains both bands: adding $2N$ to $k$ increases the phase at every half-integer by $\frac{\pi}{N} \cdot 2N \cdot (j + 0.5) = 2\pi j + \pi$, which drops full turns and flips sign by $\pi$. Thus `k = 14` lands on `-C[2]`; at `k = 22`, crossing $2N$ flips the sign once and reflecting past $N$ flips it again, returning all 6 gold points to green `+C[2]`. Across `[0, 4N]`, the sign pattern repeats cleanly as `+`, `−`, `−`, `+`.

Writing those three sections in PyTorch takes 10 lines of 1D ops—static shapes, no 2D matrix, and CUDA-Graph ready:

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

That answers our first question: why the $(H, N)$ matrix disappears and VRAM shrinks by 565×. That still leaves the second mystery from the opening: **given the exact same math, why did deleting the matrix also improve FP32 accuracy by 3,000×?**

---

## 4. Why Deleting the Matrix Improves Accuracy by 3,000×

Single-precision `float32` provides only 23 mantissa bits. The direct formula `cos((pi/N) * k * (j + 0.5)) @ signal` feeds large raw radian angles straight into `cos()`.

### 4.1 Low frequencies look fine; mid frequencies begin losing bits

Compare `k = 1` and `k = 256` on the two dials and the 23-bit mantissa bars underneath:

![At k=1 both sides keep 23/23 bits; at k=256 direct cos spends 9 bits counting 128 full turns, leaving 14/23 bits](../assets/14-ulp-1-low-mid.gif)

At `k = 1` (`0.5 turns`), both sides keep `23/23 bit` and the needle moves smoothly—which is why small unit tests rarely reveal the precision loss in direct `cos`. At `k = 256` (`128 turns`), the left dial spends `9b turns` in red just storing whole revolutions, leaving `14/23 bit` for the real fractional angle and bringing discrete ticks into view.

### 4.2 At realistic width `k = 8192`, only 8 bits remain

Scale up to `k = 8192` ($j = 4095$), and the raw angle reaches $\theta \approx 25{,}733\text{ rad} \in [2^{14}, 2^{15})$. The spacing between adjacent `float32` numbers (1 ULP) degrades to:

$$\text{ULP}(25{,}733) = 2^{14 - 23} = 2^{-9} \approx 0.00195\text{ rad} \approx 0.11^\circ$$

Watch the contrast between both sides at `k = 8192`:

![At k=8192 with 4095 turns, direct cos wastes 15 bits leaving 8/23 bits and coarse needle jumps, while rfft stays at 23/23 bits in Quadrant I](../assets/14-ulp-2-high.gif)

Fifteen red bits go solely to counting four thousand full spins, leaving only `8/23 bit` for the real phase angle so the needle jumps across coarse ticks. Summing $N = 4,096$ terms carrying $\sim 10^{-3}$ phase noise scales by $\sqrt{4096} = 64$, giving $0.002 \times 64 / \sqrt{2} \approx 0.09$—matching the measured `0.113` below.

On the right, `rfft` keeps its precision for three reasons:

- Every explicit `phase` angle remains in Quadrant I $[0, \frac{\pi}{2}]$ (`0 turns`), keeping all `23/23 bit` active for the real angle.
- Frequencies above $N$ fold via exact integer modulo with zero angle error.
- Cooley-Tukey's $\log_2(2N)$ pairwise butterfly tree yields $O(\log N \cdot \varepsilon)$ summation error instead of $O(N\varepsilon)$ linear accumulation.

Together, these effects open a three-order-of-magnitude gap. Let's check the measured numbers across grid sizes and provide a 20-line script to reproduce them.

---

## 5. Measurements and a 20-Line Repro Script

Comparing both native `float32` implementations against `float64` reference values gives the full table:

![Measured log-scale VRAM bars and G=32 full-spectrum FP64 error curves](../assets/14-no-matrix-fig5.svg)

| Grid $G$ | Length $N$ | Hidden $H$ | Direct `cos` Max Err | Mirrored `rfft` Max Err | Accuracy Gain | Dense Matrix | `rfft` Buffer | VRAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `8` | `256` | `4096` | `1.59 × 10⁻²` | **`3.90 × 10⁻⁶`** | **4,073×** | `4.0 MiB` | `0.022 MiB` | **182×** |
| `16` | `1,024` | `4096` | `2.99 × 10⁻²` | **`9.28 × 10⁻⁶`** | **3,219×** | `16.0 MiB` | `0.043 MiB` | **372×** |
| `32` | `4,096` | `4096` | `6.83 × 10⁻²` | **`3.18 × 10⁻⁵`** | **2,148×** | `64.0 MiB` | `0.125 MiB` | **512×** |
| `64` | `16,384` | `4096` | `1.46 × 10⁻¹` | **`5.14 × 10⁻⁵`** | **2,837×** | `256.0 MiB` | `0.453 MiB` | **565×** |

The green curve on the right is mirror-symmetric across `N = 4096` (`1.746 × 10⁻⁵` in both `k ∈ [1..1024]` and `k ∈ [7169..8192]`), matching Section 3's integer folding, and reaches **6,490×** lower error in the highest frequency band. The 20-line script below reproduces these numbers directly:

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

Bringing the front end from $O(HN)$ VRAM down to $O(N + H)$ memory and $O(N \log N)$ compute lets a video byte-stream model feed real-time frame features straight into vanilla vLLM's static graphs. Often, making a kernel both smaller and more accurate does not require a heavier optimization—just stepping back to look at the underlying geometry and deleting the matrix that did not need to exist.

---

### Codebase Map

Corresponding video byte-stream implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) (`v0.6.0`):

- **Mirrored `2N`-point `rfft` projection & block-feature extraction**: `pllm/workloads/video.py` (`VideoWorkload.encode`, `frame_features`)
- **Streaming video session tests**: `test/gpu/features/test_video_session.py`
