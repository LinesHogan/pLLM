# Oh My God, There's No Matrix in the VRAM! Unpacking Cosine Symmetry to Eliminate a 256 MiB Tensor in 10 Lines of 1D PyTorch

> **TL;DR**: Many vision-language models decode compressed video bitstreams into RGB frames before slicing them back into patches, even though deterministic decompression introduces zero new information; feeding codec block statistics straight into a model's hidden layer is the natural hardware co-design path. Yet when implementing that projection in PyTorch, writing down a literal "definition-style" snippet—broadcasting an $(H, N)$ cosine matrix and multiplying—burns hundreds of MiB of temporary VRAM and spends most of `float32`'s upper mantissa bits counting full turns, pushing error to $10^{-1}$. Without writing a single line of custom CUDA or Triton, unpacking the mirror symmetry and discrete folding inside that `j + 0.5` cosine sum lets us re-express the computation in 10 lines of native 1D PyTorch: the 2D matrix disappears, memory drops by 565×, and accuracy improves by three orders of magnitude.

If you step back and look at how most multimodal video models (VLMs) ingest video today, the first stage is surprisingly roundabout. You start with an H.264 or HEVC bitstream that already contains motion vectors, block partitions, and prediction residuals—and then decode it into uncompressed RGB frames tens of times larger in memory, only to chop those RGB pixels back into patches so a neural network can rediscover what moved and where the edges were.

By basic information theory, deterministically decompressing a bitstream into RGB pixels **introduces zero new information**. Motion structure, texture complexity, and residual energy were already sitting explicitly in the codec's macroblock metadata. Why not skip RGB reconstruction and let the model read the bitstream structure directly?

To teach how to build that kind of hardware-decoder (**NVDEC**) co-designed model on pLLM, we included a compact reference workload (`VideoWorkload`). Although the workload itself is pedagogical, the input pattern it demonstrates applies across a broad family of native video-stream architectures: **extract variable-resolution block maps from the bitstream, project them into a fixed-width vector of size $H$, and inject that vector into the neural network's hidden state for downstream reasoning.** Optimizing that front-end projection is therefore useful well beyond a single example model.

---

## 0. Handing the Spec to Codex: Two Issues Hidden in Four Definition-Style Lines

In `VideoWorkload`, the front end reads four $G \times G$ macroblock maps per frame: quantization parameter `qp`, `residual_energy`, `motion_magnitude`, and `segmentation`. Flattening those four maps end-to-end produces a 1D array `signal` of $N = 4 G^2$ real numbers, where `signal[j]` ($j = 0, 1, \dots, N - 1$) holds the feature value of flattened block entry `j`.

Here we hit an immediate dimension mismatch: video resolution changes $G$ (say from $8 \times 8$ to $64 \times 64$, changing $N$ from $256$ to $16{,}384$), whereas the language model's hidden width $H$ (say `4096`) is fixed, ruling out a static `nn.Linear(N, H)` layer. The classic parameter-free solution is to project `signal` onto $H$ discrete cosine waves (the same DCT-II basis used in JPEG and H.264), extracting components from coarse global layout ($k = 1$) to fine local detail ($k = H$).

Hand that goal straight to Codex, however, and watch it go brain-dead again—broadcasting the textbook equation symbol for symbol into these four lines of PyTorch:

```python
positions = torch.arange(n, dtype=torch.float32, device=device) + 0.5
frequencies = torch.arange(hidden_size, dtype=torch.float32, device=device) + 1
basis = torch.cos((pi / n) * frequencies[:, None] * positions[None, :])
delta = gain * torch.tanh((basis @ signal) / n**0.5)
```

*(Dividing by $\sqrt{N}$ normalizes scale across resolutions before `tanh` bounds the step update into $(-1, 1)$; as for why line 1 adds `+ 0.5`, unpacking the sum in Section 1 shows what it is doing.)*

On a small `N = 16` unit test, those four lines run fine. Scale the grid to a realistic $G = 64$ ($N = 16{,}384$) at hidden width $H = 4{,}096$, however, and two practical problems show up right away:

1. Temporary per-step VRAM takes **`256.0 MiB`** (`512.0 MiB` at $H = 8{,}192$), spent entirely on materializing the $(H, N)$ 2D `basis` matrix;
2. Checked against a double-precision `float64` reference, this `float32` definition-style snippet has a max absolute error of **`0.146`**.

Faced with a `256 MiB` intermediate matrix, a common instinct is to write hundreds of lines of custom Triton or CUDA to fuse the cosine evaluation and matrix multiply on the fly. Yet `basis` does not hold $H \times N$ independent learned weights—every entry comes from one structured cosine expression. Exploiting the symmetry and periodicity of those cosines replaces the whole computation with 10 lines of native 1D PyTorch built around `torch.fft.rfft`: with zero custom C++ or Triton, max error against `float64` drops from `0.146` to `5.14 × 10⁻⁵` (**2,837× more accurate**), and temporary workspace shrinks from a `256.0 MiB` 2D matrix down to four short 1D vectors totaling `0.453 MiB` (**565× smaller**)—the $(H, N)$ cosine matrix never exists in VRAM at all.

![To-scale area comparison: 256 MiB 2D cosine matrix versus four 1D vectors totaling 0.453 MiB](../assets/14-no-matrix-fig0.svg)

Watching the car cruise down the road as usual and glancing over to see nobody in the driver's seat brings back that bystander line from _Watch Dogs 2_: _"Oh my god, there's no driver in the car!"_

Truth be told, I never took _Signals and Systems_ in college, and the first time I saw how 10 lines of 1D `rfft` could make that entire 2D matrix vanish while boosting accuracy by three orders of magnitude, I thought the trick was remarkably clever. So without assuming any background in signal processing, let's work through why it works step by step—in the hope that learning it together sparks useful ideas for rewriting other "definition-style" PyTorch code.

---

## 1. Reading the Original Sum: Why Are $\frac{\pi}{N}$ and `j + 0.5` Inside the Cosine?

Writing out row $k$ of `basis @ signal` explicitly, we are computing a weighted cosine sum over the $N$ input entries:

$$C[k] = \sum_{j=0}^{N-1} x[j]\, \cos\!\left(\frac{\pi k (j + 0.5)}{N}\right), \qquad k = 1, \dots, H$$

### 1.1 What a single row is doing: picking out waves of matching speed

Multiplying an array element-by-element against a cosine of speed $k$ and summing filters for components that oscillate at the same rate. Take a 12-point array `x[0..11]` containing 2 cycles: multiplying by a 1-cycle wave (`k = 1`) yields symmetric positive and negative products that cancel to **`0.00`**, whereas multiplying by a 2-cycle wave (`k = 2`) aligns peaks with positive lobes and troughs with negative lobes (`(-) × (-) = +`), adding up to **`+6.00`**. Computing every row $k = 1 \dots H$ as a separate inner product takes $H \times N$ (`67M`) multiply-adds and broadcasts all $H$ waves into that `256 MiB` 2D matrix.

![Pointwise multiply-and-sum contrast: mismatched k=1 cancels to 0, whereas matched k=2 produces positive products summing to +6.00](../assets/14-rfft-0-dot.gif)

### 1.2 Why add `0.5`: turning a finite array into a smooth `2N` periodic sequence

To get rid of the 2D matrix, look at two curious choices inside $\frac{\pi k (j + 0.5)}{N}$: why is the base step a half-turn $\frac{\pi}{N}$ (walking only half a cycle across $N$ points when $k = 1$) instead of a full turn $\frac{2\pi}{N}$, and why sample at **`j + 0.5`** instead of integer `j`?

Both come from how you stitch a finite array into a repeating wave without a sharp jump at the seam. Suppose 4 adjacent blocks increase smoothly (`x0 < x1 < x2 < x3`). Repeating them in the same order (`[x0, x1, x2, x3, x0, x1, x2, x3]`) makes the brightest block `x3` drop straight back to the darkest block `x0` at the boundary, introducing a sharp artificial jump.

To remove that jump, treat block `j` as occupying the unit interval `[j, j+1]` with its sample sitting at the **cell center `j + 0.5`** (`0.5, 1.5, 2.5, 3.5`), and reflect the array across the right boundary $N = 4$ into the length-$2N = 8$ mirror sequence $u = [x_0, x_1, x_2, x_3, x_3, x_2, x_1, x_0]$ (`[x, flip(x)]`). Checking the spacing explains the `0.5` immediately: `3.5` sits half a step left of `4.0`, so its reflection lands at `4.5`—keeping the step across the boundary equal to `1.0`; wrapping around at `2N = 8.0` back to the next `0.5` (`8.5`) also steps by `1.0`. Every adjacent point stays spaced by `1.0` with no boundary jump, and half a cosine cycle across `[0, N]` becomes **1 full periodic cycle across `[0, 2N]`** ($\frac{\pi}{N} = \frac{2\pi}{2N}$).

![Periodic repetition introduces a sharp boundary jump, whereas reflecting cell-centered j+0.5 samples across N=4 yields a smooth 2N wave with uniform unit spacing](../assets/14-dct-0-origin.svg)

Because the mirrored second half $u[2N - 1 - j] = x[j]$ takes the exact same cosine values as the first half at symmetric `m + 0.5` positions, our $N$-point half-cycle sum equals half of the full-cycle $2N$-point sum over $u = [x, \operatorname{flip}(x)]$:

$$C[k] = \frac{1}{2} \sum_{m=0}^{2N-1} u[m]\, \cos\!\left(\frac{2\pi k (m + 0.5)}{2N}\right)$$

You might wonder: if we just needed length $2N$, did we really have to reverse the second half into `[x, flip(x)]`? What happens if we plug an unreversed repeat `[x, x]` into that $2N$ formula?

Test $N = 4$ at the lowest frequency $k = 1$ (8 points walking once around $360^\circ$): in `[x0, x1, x2, x3, x0, x1, x2, x3]`, index `0` (`x0`) and index `4` (the second `x0`) sit half a circle ($180^\circ$) apart, where cosines have opposite signs. The two `x0` terms cancel directly to `0`, and so does every other pair—wiping out every odd frequency $k = 1, 3, 5 \dots$ to `0.00`. Reversing into `[x, flip(x)]` is what places paired samples at top-bottom mirror angles where cosines share the same sign and add up.

![Unreversed repeat x,x places duplicate samples 180 degrees apart at odd frequencies and cancels the sum to zero](../assets/14-dct-1-repeat.gif)

---

## 2. Collapsing the 2D Matrix to 1D: From Angle Addition Straight to `rfft`

Rewriting our sum as a full-cycle $2N$-point sum appears at first to double the array length, yet this transformation opens up a decisive optimization opportunity: **once we separate index $m$ from the constant `0.5` offset inside the cosine, the entire 2D matrix collapses into a built-in 1D fast transform, dropping our workspace to 1D.**

### 2.1 Pulling `0.5` out of the sum: complex numbers pop out on their own

Split the angle inside the cosine into two parts: $\frac{2\pi k (m + 0.5)}{2N} = \theta_m + \phi_k$, where $\theta_m = \frac{2\pi k m}{2N}$ varies with summation index $m$ while the half-step angle $\phi_k = \frac{\pi k}{2N}$ depends only on $k$. Using the high-school angle-addition identity $\cos(\theta_m + \phi_k) = \cos\theta_m\cos\phi_k - \sin\theta_m\sin\phi_k$ pulls $\phi_k$ outside the sum:

$$C[k] = \frac{1}{2}\Bigg[\cos\phi_k \underbrace{\sum_{m=0}^{2N-1} u[m]\cos\frac{2\pi k m}{2N}}_{\operatorname{Re}(X[k])} + \sin\phi_k \underbrace{\left(-\sum_{m=0}^{2N-1} u[m]\sin\frac{2\pi k m}{2N}\right)}_{\operatorname{Im}(X[k])}\Bigg]$$

Pause and look at the two sums left inside those brackets—**wait a second: one sums against $\cos\theta_m$, the other against $-\sin\theta_m$. Pair them together as `(Re, Im)`, and isn't that just a complex number?**

Specifically, $X[k] = \operatorname{Re}(X[k]) + i\,\operatorname{Im}(X[k])$ is the standard $2N$-point Discrete Fourier Transform (DFT) of $u$. We never brought in complex numbers for show—separating `0.5` from `m` via $\cos(\theta_m + \phi_k)$ demanded both the real and imaginary parts on its own.

### 2.2 Why forming complex numbers computes every frequency at once without a 2D matrix

Viewing each `(u[m] cos θ_m, −u[m] sin θ_m)` term as a 2D vector of length $u[m]$ at angle $-\theta_m$ on the unit circle makes $X[k]$ their 2D vector sum: when the winding count mismatches the signal's period (1 lap for a 2-cycle signal at `k = 1`), the two peaks pull in opposite directions and cancel to `0.00`; when the winding count matches (`k = 2`), both peaks align on the same side and sum to `+6.00`. *(Using $-\theta_m$ clockwise rather than $+\theta_m$ counter-clockwise is merely a sign convention: $\cos(-\theta) = \cos\theta$ leaves the real part unchanged, and PyTorch's standard FFT uses $-\theta_m$ matching the minus sign in our imaginary part above.)*

![2D vector summation on the unit circle: mismatched frequency k=1 cancels opposing peaks to 0, while matched frequency k=2 aligns peaks to +6.00](../assets/14-rfft-1-wind.gif)

Bundling `Re` and `Im` into complex numbers buys two immediate engineering wins:

1. **All frequencies in $O(N \log N)$ inside 1D buffers**: If you only keep the 1D real sum $\sum u[m]\cos\theta_m$, different frequencies cannot share partial work; once paired into a 2D complex number `(Re, Im)`, rotating an already-summed sub-vector by an angle takes one complex multiply without touching the raw array again. Fast Fourier Transform (`FFT`) uses that property to merge even- and odd-indexed partial sums in a binary tree across $\log_2(2N)$ stages—no 2D matrix needed.
2. **Skipping the redundant upper half via `rfft`**: Because $u[m]$ is real, entry $M - k$ in the second half of an $M = 2N$ frequency array (for example `k = 7` when $M = 8$, where stepping `7/8` of a circle clockwise lands at the mirror image of `1/8` clockwise) always has the **same `Re` and negated `Im`** as entry $k$. With zero new numbers in the second half, `torch.fft.rfft(u)` drops indices above $N$ and returns the 1D complex vector `X[0 .. N]` of length $N + 1$.

![Symmetry of an M=8 real FFT: frequency M-k has the same real part and negated imaginary part as frequency k, allowing rfft to compute only the first half](../assets/14-rfft-2-mirror.gif)

### 2.3 Multiplying the half-step angle back in: why can't we just take `.real`?

Once `X = torch.fft.rfft(u)` is in hand, a natural question arises: **if the real part of a Fourier transform is already the cosine sum, why can't we write `0.5 * X.real` and stop there? Why do we still need `X.imag`?**

Because `rfft` only knows integer array indices `m = 0, 1, ..., 2N - 1`—it has not applied the half-step offset $\phi_k = \frac{\pi k}{2N}$ we factored out in Section 2.1. Check the numbers on a 4-point ramp at $k = 1$: before rotating by $\phi_k$, `0.5 * X.real` gives only `+0.93`, falling short of the true value `C[1] = +1.01`, while the missing `+0.39` sits inside `0.5 * X.imag`. Throwing away `.imag` early would lose that term; plugging both parts back into Section 2.1's `0.5 * (X.real * cos(φ_k) + X.imag * sin(φ_k))` applies the half-step rotation and recovers $C[0 \dots N]$. And since $k \le N$, every angle $\phi_k = \frac{\pi k}{2N}$ stays at or below $90^\circ$, inside Quadrant I ($[0, \frac{\pi}{2}]$).

![Applying the -pi*k/2N half-step rotation aligns integer rfft indices back onto j+0.5 centers and recovers full C1](../assets/14-dct-2-snap.gif)

---

## 3. When the Hidden Layer Is Wider Than the Input ($H > N$): Where Do Rows Above $N$ Come From?

Section 2 gave us a 1D vector `C[0 .. N]` of length $N + 1$. When the video block grid is dense (say $G = 64$, so $N = 16{,}384 \ge H = 4{,}096$), slicing the first $H$ entries finishes the job; **when the input video resolution is coarse (say $G = 8$, where $N$ is only $256$) while the hidden layer still expects $H = 4{,}096$ features, `C[0 .. 256]` is far too short—we are still missing rows $k = 257 \dots 4{,}096$.**

The tempting fix is calling `rfft(u, n=2*H)` to zero-pad the input and get $H + 1$ outputs. Plugging zero-padding back into the formula shows why it breaks: changing the transform length from $2N$ to $2H$ replaces denominator $N$ inside $\cos\!\left(\frac{\pi k (j + 0.5)}{N}\right)$ with $H$, interpolating finer frequencies inside `[0, N]` rather than computing rows $k > N$ at fixed denominator $N$.

Without zero-padding, how do we get those three thousand extra rows? Substituting $k > N$ into our half-integer sample points `j + 0.5` reveals that zero extra transforms are needed—every single one folds back onto `C[0 .. N]`.

### 3.1 First handle $N < k \le 2N$: fast and slow waves take identical values on half-integers

Plotted as continuous curves, a 10-cycle fast wave ($k = 10$) and a 2-cycle slow wave ($k = 2$) look completely different; our sum, however, **only evaluates them at the $N$ discrete half-integers `j + 0.5`** ($j = 0, \dots, N - 1$), ignoring whatever happens in between.

Write out the angle for $k = 2N - r$ ($0 \le r \le N$) at `j + 0.5`:

$$\frac{\pi (2N - r)(j + 0.5)}{N} = 2\pi j + \pi - \frac{\pi r (j + 0.5)}{N}$$

Because $j$ is an integer, $2\pi j$ adds whole turns that leave $\cos$ unchanged, while the extra half-turn $\pi$ flips its sign once—so $\cos\!\left(\frac{\pi (2N - r)(j + 0.5)}{N}\right) = -\cos\!\left(\frac{\pi r (j + 0.5)}{N}\right)$ at every sample, giving $C[2N - r] = -C[r]$. At $N = 6$, `k = 10` ($= 2N - 2$) matches `-C[2]` across all 6 half-integers `0.5, 1.5, ..., 5.5`; nudge the sample points off half-integers to `j + 0.18`, where $2\pi \times 0.18$ is no longer a full turn, and the two waves diverge immediately.

![At half-integer points j+0.5, fast wave k=10 equals -C2 at every sample, whereas shifting off-grid to j+0.18 splits them apart](../assets/14-fold-1-first.gif)

### 3.2 Beyond $2N$: completing the `4N` cycle and the final 10-line code

Section 3.1's reflected index `2N - k` only covers $N < k \le 2N$ (for $N = 256$, up to $k = 512$). **As soon as $k$ rises past $2N$ (from `513` up to `4096`), `2N - k` goes negative and can no longer index `C[0 .. N]` directly.**

To handle arbitrarily large $k$, check what happens each time $k$ advances by a full block of $2N$: at every half-integer `j + 0.5`, the angle increases by $\frac{\pi}{N}\cdot 2N\cdot(j + 0.5) = 2\pi j + \pi$—again whole turns plus $\pi$, flipping the cosine's sign once. So we first reduce `r = k % (2 * N)` into `[0, 2N)`, reflect `r > N` to `2N - r` via Section 3.1, and XOR the two sign-flip conditions:

- For $k \in [2N, 3N]$ (e.g. `k = 14` at $N = 6$): crossing $2N$ once flips the sign while `r = 2 ≤ N` needs no reflection, giving `-C[2]`;
- For $k \in [3N, 4N]$ (e.g. `k = 22`): crossing $2N$ flips once and reflecting `r = 10 > N` flips a second time, canceling back to `+C[2]`.

![Advancing frequency by 2N flips sign once, forming a full 4N cycle with band signs +, -, -, +](../assets/14-fold-2-period.gif)

Signs repeat every $4N$ steps as `+`, `−`, `−`, `+`. Combining Section 2's 1D `rfft` with integer folding gives all 10 lines of `VideoWorkload.encode`—1D vectors throughout, static tensor shapes, ready for CUDA Graph capture:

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

That completes the 565× memory drop. One question from Section 0 remains: **both snippets compute the exact same real-valued formula—why is the matrix-free `float32` code nearly three thousand times more accurate?**

---

## 4. Why Deleting the Matrix Is More Accurate: Where Do `float32`'s 23 Mantissa Bits Go?

An IEEE 754 `float32` number has **23 binary mantissa bits** (roughly 7 decimal significant digits), and the gap between two adjacent representable floats near a given magnitude is **1 ULP** (*Unit in the Last Place*).

Because $\cos(\theta)$ repeats every $2\pi$, only the **fractional angle** left after stripping whole turns determines the output; integer turn counts carry zero angle information. When an unreduced angle $\theta$ spanning thousands of turns is stored directly in `float32`, the upper mantissa bits must encode which thousandth turn the angle is on, leaving far fewer bits for the fractional angle and widening `1 ULP`.

### 4.1 Why small unit tests never catch the error

Codex's definition-style code evaluates `cos((pi/N) * k * (j + 0.5))` on raw unreduced angles. At `k = 1` (at most half a turn), the integer turn count is zero and all 23 mantissa bits represent fractional angle—which is why a small `N = 16` test passes cleanly. By `k = 256` (up to 128 full turns, magnitude near $2^9\text{ rad}$), encoding whole turns already consumes 9 upper mantissa bits, leaving 14 bits for fractional phase.

![At k=1 all 23 mantissa bits represent phase, whereas at k=256 (128 turns) direct cos spends 9 mantissa bits on whole turns](../assets/14-ulp-1-low-mid.gif)

### 4.2 At `k = 8192`: whole turns consume 15 of the 23 mantissa bits

At hidden width `k = 8192` ($j = 4095$), the raw angle reaches $\theta \approx 25{,}733\text{ rad}$ (**4,095 full turns**, in $[2^{14}, 2^{15})$). Fifteen of the 23 mantissa bits go to counting whole turns, leaving only **8 bits of effective angle precision** and coarsening `1 ULP` to:

$$\text{ULP}(25{,}733) = 2^{14 - 23} = 2^{-9} \approx 0.00195\text{ rad} \approx 0.11^\circ$$

Each `cos()` evaluation then carries ~$10^{-3}$ phase-truncation error; summing $N = 4{,}096$ perturbed terms sequentially in a matrix multiply scales random error by $\sqrt{4096} = 64$, reaching $0.002 \times 64 / \sqrt{2} \approx 0.09$—matching the observed `0.1`-scale drift. *(Even reducing indices modulo $2N$ before calling `cos` on the 2D matrix would still incur `256 MiB` of VRAM, $O(HN)$ work, and $O(N)$ sequential summation rounding.)*

![At k=8192 (4095 turns), direct cos retains only 8 effective phase bits, whereas mirrored rfft stays in Quadrant I with all 23 mantissa bits](../assets/14-ulp-2-high.gif)

The 1D mirrored `rfft` version avoids both losses while dropping the matrix:

- **Zero mantissa bits wasted on full turns**: Every explicit half-step angle $\phi_k = \frac{\pi k}{2N}$ in Section 2 stays at or below $90^\circ$ (0 whole turns, all 23 mantissa bits active), and rows $k > N$ in Section 3 strip whole periods via exact integer modulo `k % (2 * n)` before touching floating point.
- **Pairwise tree summation**: FFT's butterfly tree adds elements in balanced pairs across $\log_2(2N)$ levels, keeping rounding growth at $O(\log N)$ rather than $O(N)$.

---

## 5. Measurements and 20-Line Reproduction Script

Measured memory footprint and max absolute `float32` error against a `float64` reference across grid sizes:

![Log-scale VRAM comparison across grid sizes and G=32 full-spectrum FP64 error curves](../assets/14-no-matrix-fig5.svg)

| Grid $G$ | Length $N$ | Hidden $H$ | Direct `cos` Max Err | Mirrored `rfft` Max Err | Accuracy Gain | Dense Matrix | `rfft` Buffer | VRAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `8` | `256` | `4096` | `1.59 × 10⁻²` | **`3.90 × 10⁻⁶`** | **4,073×** | `4.0 MiB` | `0.022 MiB` | **182×** |
| `16` | `1,024` | `4096` | `2.99 × 10⁻²` | **`9.28 × 10⁻⁶`** | **3,219×** | `16.0 MiB` | `0.043 MiB` | **372×** |
| `32` | `4,096` | `4096` | `6.83 × 10⁻²` | **`3.18 × 10⁻⁵`** | **2,148×** | `64.0 MiB` | `0.125 MiB` | **512×** |
| `64` | `16,384` | `4096` | `1.46 × 10⁻¹` | **`5.14 × 10⁻⁵`** | **2,837×** | `256.0 MiB` | `0.453 MiB` | **565×** |

Across the $G = 32$ ($N = 4{,}096, H = 8{,}192$) spectrum, the mirrored `rfft` error profile is symmetric around folding point `N = 4096` (`1.746 × 10⁻⁵` across both `k ∈ [1..1024]` and `k ∈ [7169..8192]`), confirming Section 3's integer folding and reaching **6,490×** lower error at the top frequency band. Run these 20 standalone lines to reproduce:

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

Returning to both themes from the opening: on the multimodal input side, skipping RGB decompression and projecting bitstream macroblock statistics directly avoids data movement that adds zero new information; and on the operator side, when Codex hands you a memory-hungry "definition-style" PyTorch broadcast, take a moment to unpack the symmetry and periodicity inside the formula before writing custom CUDA kernels—often, reassembling existing 1D primitives makes that big intermediate matrix unnecessary from the start.

---

### Codebase Map

Corresponding reference implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) (`v0.6.0`):

- **Mirrored `2N`-point `rfft` projection & bitstream block-feature example**: `pllm/workloads/video.py` (`VideoWorkload.encode`, `frame_features`)
- **Streaming video session tests**: `test/gpu/features/test_video_session.py`
