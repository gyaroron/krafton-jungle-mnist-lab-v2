# 순전파는 왜 값을 저장할까? — 학습 한 사이클 따라가기

> 4장 슬라이드 · `mnist-lab-v2` 코드 기준

---

## Slide 1 / 4 — 손실값만으로는 기울기를 알 수 없다

> **핵심 메시지** — 실제 손실 `SoftmaxWithLoss`에서도 손실이 같은데 기울기가 다를 수 있다. 그래서 순전파(`forward`)는 손실 숫자를 돌려주면서 **확률과 정답을 따로 저장**하고, 역전파(`backward`)는 **그 값을 다시 읽어** 기울기를 계산한다.

<img src="docs/presentation/assets/slide1_loss_value_light.svg" alt="손실 0.6931은 어떻게 나오나 — SoftmaxWithLoss.forward(losses.py 54 ~ 62행), 이미지 1장 · 정답 클래스 0. 점수 S = [0, 0] → 55행 exp → [1, 1] → 56행 ÷ (1 + 1) → self.y_prob = [0.5, 0.5] (확률 P, 56행 저장) → 59행 정답 entry → P0 = 0.5 → 61행 −ln → 손실 L = 0.6931 (62행 반환). P0 = e⁰ / (e⁰ + e⁰) = 1 / 2 = 0.5, L = −ln 0.5 = ln 2 ≈ 0.6931. 아래 그래프: 손실 L = −ln(정답 entry 확률 p). p = 0.5 → L = 0.6931 (클래스 2개 · 점수 같음, 이 발표의 예시), p = 0.1 → L = 2.3026 (클래스 10개 · 점수 모두 같음, 학습 시작 손실). 확률이 클수록 손실이 작다: p = 1 → L = 0. 경우 A · B 모두 정답 entry 확률이 0.5라서 손실이 0.6931로 같다 → 손실 숫자만으로는 어느 entry가 정답인지 알 수 없다." width="830">

### ① 관찰 — 손실은 둘 다 0.6931인데, 움직이는 방향은 반대

<img src="docs/presentation/assets/slide1_loss_curve_light.svg" alt="실제 손실 SoftmaxWithLoss, 클래스 2개. 가로축 = 클래스 0 점수 s0 (s1 = 0 고정), 세로축 = 손실 L. 경우 A(정답 클래스 0): L = −ln P0, s0가 커질수록 손실 감소. 경우 B(정답 클래스 1): L = −ln P1, s0가 커질수록 손실 증가. s0 = 0에서 두 경우 모두 P = [0.5, 0.5], L = 0.6931로 같고, 기울기는 정답 0이면 −0.5(손실 감소), 정답 1이면 +0.5(손실 증가)로 반대다." width="720">

| 점수 $`S=[0,\;0]`$에서 | 손실 $`L`$ | $`s_0`$를 $`+0.01`$ 하면 | 기울기 $`\partial L/\partial s_0`$ |
|---|---:|---|---:|
| 경우 A · 정답 클래스 `0` | $`0.6931`$ | $`0.6882`$ → **0.0050 감소** ↘ | $`-0.5`$ |
| 경우 B · 정답 클래스 `1` | $`0.6931`$ | $`0.6982`$ → **0.0050 증가** ↗ | $`+0.5`$ |

### ② 이유 — 기울기 공식 안에 정답 $`T`$가 들어 있다

```math
\begin{aligned}
&P=\mathrm{softmax}(S),\qquad L=-\ln P_{\text{정답}} \quad\Longrightarrow\quad \frac{\partial L}{\partial s_0}=P_0-T_0 \\
&\text{A (정답 0): } 0.5-1=-0.5 \qquad \text{B (정답 1): } 0.5-0=+0.5
\end{aligned}
```

**계산 과정** — $`L=-\ln P_{\text{정답}}`$을 $`s_0`$로 미분하면, 두 경우는 **정답 entry의 점수 $`-s_{\text{정답}}`$ 항 하나**만 다르다

```math
\begin{aligned}
P_0 &= \frac{e^{s_0}}{e^{s_0}+e^{s_1}} = \frac{e^{0}}{e^{0}+e^{0}} = 0.5 \\[6pt]
\text{A (정답 0):}\quad L &= -\ln P_0 = -s_0+\ln\!\left(e^{s_0}+e^{s_1}\right) \\
\frac{\partial L}{\partial s_0} &= \underbrace{-1}_{-s_0\text{를 미분}} + \underbrace{\frac{e^{s_0}}{e^{s_0}+e^{s_1}}}_{=\,P_0} = P_0-1 = 0.5-1 = \mathbf{-0.5} \\[6pt]
\text{B (정답 1):}\quad L &= -\ln P_1 = -s_1+\ln\!\left(e^{s_0}+e^{s_1}\right) \\
\frac{\partial L}{\partial s_0} &= \underbrace{0}_{-s_1\text{에는 }s_0\text{가 없음}} + \underbrace{\frac{e^{s_0}}{e^{s_0}+e^{s_1}}}_{=\,P_0} = P_0-0 = 0.5-0 = \mathbf{+0.5}
\end{aligned}
```

- 두 경우 모두 뒤쪽 $`P_0=0.5`$는 같다 → 손실 $`0.6931`$도 같다
- 앞쪽 항만 다르다: 정답이 $`0`$이면 $`-1`$, 정답이 $`1`$이면 $`0`$ → 이것이 원-핫 정답 $`T_0`$($`1`$ 또는 $`0`$)이다

- 손실 $`0.6931`$ = 숫자 하나 → 어느 클래스가 정답이었는지 정보가 없다
- 기울기 $`P-T`$ = **이번 확률 $`P`$와 정답 $`T`$** 를 알아야 계산된다

### ③ 그래서 코드는 — `forward`가 확률과 정답을 저장하고, 손실 숫자 하나를 반환한다

```python
# src/losses.py — SoftmaxWithLoss.forward()
shifted = logits - np.max(logits, axis=1, keepdims=True)    # 54행: 큰 수 넘침 방지
exp_x = np.exp(shifted)                                     # 55행
self.y_prob = exp_x / np.sum(exp_x, axis=1, keepdims=True)  # 56행: ① 저장 — 확률 P
batch_size = logits.shape[0]                                # 57행
self.y_true = y_true                                        # 58행: ① 저장 — 정답
# 59행: 정답 entry 확률
correct_probs = self.y_prob[np.arange(batch_size), self.y_true]
clipped_probs = np.clip(correct_probs, 1e-7, 1.0)           # 60행: log(0) 방지
sample_losses = -np.log(clipped_probs)                      # 61행: 이미지별 손실
return np.mean(sample_losses)                               # 62행: ② 반환 — 숫자 하나
```

| | 경우 A · 정답 `0` | 경우 B · 정답 `1` |
|---|---|---|
| ① 저장 `self.y_prob` · `self.y_true` | `[[0.5, 0.5]]` · `[0]` | `[[0.5, 0.5]]` · `[1]` |
| ② 반환 `return` | $`-\ln 0.5\approx\mathbf{0.6931}`$ | $`-\ln 0.5\approx\mathbf{0.6931}`$ |
| ③ 저장값으로 계산한 기울기 (2장 `backward`) | $`\mathbf{[-0.5,\;+0.5]}`$ | $`\mathbf{[+0.5,\;-0.5]}`$ |

<img src="docs/presentation/assets/slide1_forward_matrix_light.svg" alt="SoftmaxWithLoss.forward(losses.py 54 ~ 62행)를 경우 A · B 한 배치(B = 2)로 본 행렬. 행 = 이미지(A 정답 0, B 정답 1), 열 = 클래스 0 · 1. logits S = [[0, 0], [0, 0]] → softmax(54 ~ 56행) → self.y_prob = [[0.5, 0.5], [0.5, 0.5]] (56행 저장), self.y_true = [0, 1] (58행 저장). 59행이 정답 entry(행 0 열 0, 행 1 열 1)의 확률만 골라 [0.5, 0.5] → 60 ~ 61행 −ln → 이미지별 손실 [0.6931, 0.6931] → 62행 평균 → return 0.6931 (숫자 하나). 반환값 0.6931 하나에는 어느 entry가 정답이었는지가 남지 않는다 → 그래서 forward가 self.y_prob · self.y_true를 따로 저장한다." width="830">

<sub>참고: 『밑바닥부터 시작하는 딥러닝 1』 4장 121 ~ 128쪽(미분 · 수치 미분 · 기울기), 5장 176 ~ 179쪽(Softmax-with-Loss 계층)</sub>

---

## Slide 2 / 4 — 각 계층은 역전파에 필요한 값을 자기 객체에 저장한다

> **핵심 메시지** — 손실 숫자 하나에는 "어느 클래스가 정답이었는지"가 없다. 그 정보는 `SoftmaxWithLoss`가 저장한 `self.y_true`에 있고, 다른 계층도 같은 방식으로 **자기 계산에 쓴 값**을 저장한다.

### ① 관찰 — 같은 예측 · 같은 손실인데, 기울기는 정반대

| 이미지 1장 · 클래스 2개 | 경우 A · 정답 클래스 `0` | 경우 B · 정답 클래스 `1` |
|---|---:|---:|
| 모델 확률 `self.y_prob` | `[0.5, 0.5]` | `[0.5, 0.5]` |
| 저장한 정답 `self.y_true` | `[0]` | `[1]` |
| 반환한 손실 | $`-\ln 0.5\approx0.6931`$ | $`-\ln 0.5\approx0.6931`$ |
| **두 점수에 대한 기울기** | $`\mathbf{[-0.5,\;+0.5]}`$ | $`\mathbf{[+0.5,\;-0.5]}`$ |

### ② 이유 — 기울기 식에 정답 $`T`$가 들어 있다

```math
\frac{\partial L}{\partial S}=\frac{P-T}{B}
\qquad
\text{A: }\;[0.5,\,0.5]-[1,\,0]=[-0.5,\,+0.5]
\qquad
\text{B: }\;[0.5,\,0.5]-[0,\,1]=[+0.5,\,-0.5]
```

```python
# src/losses.py — SoftmaxWithLoss.backward()
dx = self.y_prob.copy()                         # 82행: 저장한 확률 P에서 시작
dx[np.arange(dx.shape[0]), self.y_true] -= 1    # 83행: 저장한 정답 위치에서 1을 뺌
dx /= dx.shape[0]                               # 84행: 이미지 수 B로 나눔
return dx                                       # 85행: 점수별 기울기 (B, 10)
```

<img src="docs/presentation/assets/slide2_matrix_grad_light.svg" alt="경우 A · B를 한 배치(B = 2)로 묶은 행렬. 행 = 이미지(A 정답 0, B 정답 1), 열 = 클래스 0 · 1. P = [[0.5, 0.5], [0.5, 0.5]] → 83행이 self.y_true = [0, 1]이 가리키는 entry(행 0 열 0, 행 1 열 1)에서 1을 빼 P − T = [[−0.5, +0.5], [+0.5, −0.5]] → 84행이 B = 2로 나눠 dx = [[−0.25, +0.25], [+0.25, −0.25]]." width="830">

- 음수 원소 = 그 클래스의 점수를 높이면 손실이 **내려간다**
- 양수 원소 = 그 클래스의 점수를 높이면 손실이 **올라간다**

### ③ 모델 전체 — 계층마다 저장하고, 역전파가 거꾸로 읽는다

<img src="docs/presentation/assets/slide2_layer_storage_light.svg" alt="Affine 1 → ReLU → Affine 2 → SoftmaxWithLoss. 각 계층이 저장하는 값(X, mask, A, 확률과 정답)과 역전파에서 그 값을 쓰는 식(dW1 = X.T @ dout, dx[mask] = 0, dW2 = A.T @ dout, dx = (P − T)/B)." width="720">

<img src="docs/presentation/assets/slide2_storage_table_light.svg" alt="계층별 저장 위치 · 순전파에서 저장하는 실제 코드 · 역전파 식. Affine1: layers.py:53, self.x = x, dW1 = X전치 · dout. ReLU: activations.py:37, self.mask = (x <= 0), dx[mask] = 0. Affine2: layers.py:53, self.x = x, dW2 = A전치 · dout. SoftmaxWithLoss: losses.py:56, self.y_prob = exp_x / np.sum(exp_x, axis=1, keepdims=True), losses.py:58, self.y_true = y_true, dx = (P − T) / B." width="904">

<sub>`Affine1` · `Affine2`는 같은 53행 `self.x = x`를 실행하지만 서로 다른 객체라, 각자 자기 입력(픽셀 X · 은닉 출력 A)을 저장한다.</sub>

```python
# src/training.py — 학습 루프
# 72행: 손실(숫자 하나) 반환 + 확률 · 정답 저장
loss = criterion.forward(logits, y_batch)
# 74행: 안쪽 criterion.backward() → (P−T)/B,
#       바깥쪽 model.backward() → Affine2 → ReLU → Affine1 순서로 거꾸로 읽음
model.backward(criterion.backward())
```

<sub>참고: 『밑바닥부터 시작하는 딥러닝 1』 5장 165 ~ 166쪽(ReLU 마스크), 170 ~ 175쪽(Affine), 176 ~ 179쪽(Softmax-with-Loss) · 두 Affine 객체 생성은 `src/network.py` 61 ~ 62행</sub>

---

## Slide 3 / 4 — 숫자로 한 사이클: 역전파는 순전파가 저장한 값을 거꾸로 읽는다

> **핵심 메시지** — 모델을 숫자 몇 개로 줄이면 한 사이클을 손으로 계산할 수 있다. 역전파에서 나오는 **모든 기울기**는 순전파가 **저장해 둔 값**($`X`$ · mask · $`A`$ · $`P`$ · $`T`$)으로 계산된다.

### ① 설정 — 실제 모델 784 → 128 → 10을 1 → 1 → 2로 줄인다

| 입력 | Affine1 가중치 | Affine2 가중치 | 정답 |
|---|---|---|---|
| $`X=[[2]]`$ | $`W_1=[[0.5]],\;b_1=[0]`$ | $`W_2=[[0,\;1]],\;b_2=[0,\;-1]`$ | 클래스 `0` → $`T=[1,\;0]`$ |

### ② 한 사이클 — 위는 순전파, 아래는 역전파

<img src="docs/presentation/assets/slide3_one_cycle_light.svg" alt="순전파: Affine1 h = 2 × 0.5 + 0 = 1.0, ReLU A = 1.0, Affine2 S = [0, 0], SoftmaxWithLoss L = −ln 0.5 ≈ 0.6931. 저장: Affine1 self.x = 2, ReLU self.mask = False, Affine2 self.x = 1.0, SoftmaxWithLoss y_prob = [0.5, 0.5] · y_true = [0]. 역전파: G2 = [−0.5, +0.5], dW2 = [[−0.5, +0.5]], db2 = [−0.5, +0.5], dA = 0.5, ReLU 통과 dh = 0.5, dW1 = 1.0, db1 = 0.5, dX = 0.25. 파란 글자와 점선: 저장값이 역전파 결과에서 쓰이는 자리 — Affine1의 2 → dW1 = 2 × 0.5, ReLU의 mask = False → 통과, Affine2의 1.0 → dW2 = 1.0 × G2, SoftmaxWithLoss의 P · T → G2 = P − T." width="834">

### ③ 역전파 계산 — 순전파가 저장해 둔 값(식에서 파란 글자)이 그대로 들어간다

```math
\begin{aligned}
G_2  &= \tfrac{{\color{#2a78d6}P}-{\color{#2a78d6}T}}{B} = {\color{#2a78d6}[0.5,\,0.5]}-{\color{#2a78d6}[1,\,0]} = [-0.5,\,+0.5] && \leftarrow\ \text{SoftmaxWithLoss가 저장} \\
dW_2 &= {\color{#2a78d6}A}^\mathsf{T}G_2 = {\color{#2a78d6}1.0}\times[-0.5,\,+0.5] = [[-0.5,\,+0.5]] && \leftarrow\ \text{Affine2가 저장} \\
db_2 &= \textstyle\sum G_2 = [-0.5,\,+0.5] \\
dA   &= G_2W_2^\mathsf{T} = (-0.5)(0)+(+0.5)(1) = 0.5 \\
dh   &= dA = 0.5\quad({\color{#2a78d6}\text{mask}=\text{False}}\Rightarrow\text{통과}) && \leftarrow\ \text{ReLU가 저장} \\
dW_1 &= {\color{#2a78d6}X}^\mathsf{T}dh = {\color{#2a78d6}2}\times0.5 = 1.0 && \leftarrow\ \text{Affine1이 저장} \\
db_1 &= 0.5,\qquad dX = dh\,W_1^\mathsf{T} = 0.5\times0.5 = 0.25
\end{aligned}
```

<img src="docs/presentation/assets/slide3_source_table_light.svg" alt="순전파가 저장한 값 · 저장한 계층 · 저장 위치 · 순전파에서 저장한 실제 코드. P = [0.5, 0.5]: SoftmaxWithLoss, losses.py:56, self.y_prob = exp_x / np.sum(exp_x, axis=1, keepdims=True). T = [1, 0]: SoftmaxWithLoss, losses.py:58, self.y_true = y_true. A = 1.0: Affine2, layers.py:53, self.x = x. mask = False: ReLU, activations.py:37, self.mask = (x <= 0). X = 2: Affine1, layers.py:53, self.x = x." width="970">

<sub>순전파가 저장한 값이 아닌 것: $`W_1`$ · $`W_2`$는 순전파 기록이 아니라 계층이 원래 가진 가중치(parameter)이고, $`G_2`$ · $`dA`$ · $`dh`$는 역전파가 방금 계산해 넘긴 값이다.</sub>

### ④ 코드 — 위 계산을 하는 실제 줄

```python
# src/network.py — Network.backward()
for layer in reversed(self.layers):   # 110행: Affine2 → ReLU → Affine1 순서
    dout = layer.backward(dout)       # 111행: 받은 기울기를 앞 계층으로 넘김

# src/layers.py — Affine.backward()
self.dW = self.x.T @ dout             # 79행: 저장한 입력 x  → dW₂ · dW₁
self.db = np.sum(dout, axis=0)        # 80행: 배치 방향 합  → db₂ · db₁
dx = dout @ self.W.T                  # 81행: 앞 계층으로   → dA · dX

# src/activations.py — ReLU.backward()
dx = dout.copy()                      # 60행
dx[self.mask] = 0                     # 61행: 저장한 mask가 False → 0.5 그대로 통과
```

<img src="docs/presentation/assets/slide3_matrix_xt_dout_light.svg" alt="79행 self.dW = self.x.T @ dout을 tests/test_affine.py 숫자로 본 행렬. X = [[1, 2], [3, 4]] (샘플, 특성) → 전치 Xᵀ = [[1, 3], [2, 4]] (특성, 샘플), dout = [[1, 0, −1], [2, 1, 0]] (샘플, 출력), dW = [[7, 3, −1], [10, 4, −2]] (특성, 출력). dW[0, 0] = 1×1 + 3×2 = 7: 두 샘플에서 꺼낸 같은 특성 [1, 3]과 두 샘플의 출력 0 기울기 [1, 2]를 같은 샘플끼리 짝지어 곱하고 더한다. .T를 빼면 첫 entry가 1×1 + 2×2 = 5로 틀린 값이 된다. 실제 모델: (784, B) @ (B, 128) = (784, 128), 가운데 B = 샘플마다 곱해서 모두 더하는 축." width="830">

<img src="docs/presentation/assets/slide3_why_transpose_light.svg" alt="왜 X를 전치하는가. ① 가중치 W[0, 0] 하나를 두 샘플이 함께 쓴다: Y[0,0] = 1 · W[0,0] + 2 · W[1,0] + b[0], Y[1,0] = 3 · W[0,0] + 4 · W[1,0] + b[0]. W[0,0]을 +0.01 하면 Y[0,0]은 +0.01, Y[1,0]은 +0.03. ② 그래서 기울기는 같은 샘플끼리 곱해서 모두 더한다: dW[i, j] = Σ(샘플 b) X[b, i] × dout[b, j], dW[0, 0] = 1 × 1 + 3 × 2 = 7. ③ 행렬 곱 @는 왼쪽 행렬의 행과 오른쪽 행렬의 열을 순서대로 짝지어 곱한다. 전치 없이 X @ dout: X의 행 [1, 2]는 샘플 0의 두 특성이라 2 × 2에서 샘플 0의 특성 1과 샘플 1의 기울기를 곱해 5가 된다(틀림). 전치해서 Xᵀ @ dout: Xᵀ의 행 [1, 3]은 특성 0을 두 샘플에서 모은 것이라 1 × 1(샘플 0), 3 × 2(샘플 1)로 같은 샘플끼리 곱해 7 = dW[0, 0]. 실제 모델: X (B, 784) @ dout (B, 128)은 784 ≠ B라 계산 불가, Xᵀ (784, B) @ (B, 128) = (784, 128) = W와 같은 모양." width="830">

<sub>행렬 예시 숫자: `tests/test_affine.py` 61 ~ 71행(`test_backward_dW_value`) — 기대값 `[[7, 3, -1], [10, 4, -2]]`</sub>

<sub>참고: 『밑바닥부터 시작하는 딥러닝 1』 5장 165 ~ 166쪽(ReLU 역전파), 170 ~ 175쪽(Affine 역전파), 176 ~ 179쪽(Softmax-with-Loss 역전파) · 계산한 기울기를 모으는 곳은 `src/network.py` 113 ~ 116행</sub>

---

## Slide 4 / 4 — 기울기 반대 방향으로 한 걸음: 같은 이미지의 손실이 줄었다

> **핵심 메시지** — SGD(Stochastic Gradient Descent, 확률적 경사 하강법)가 3장의 기울기를 학습률 $`\eta=0.1`$만큼 빼서 가중치를 고치면, 같은 이미지의 손실이 $`0.6931 \rightarrow 0.503`$으로 내려간다. 이 한 사이클을 **4,690번** 반복하는 것이 학습이다.

### ① 갱신 — 가중치에서 학습률 × 기울기를 뺀다

```math
W \leftarrow W - \eta\,\frac{\partial L}{\partial W}\qquad(\eta = 0.1)
```

```python
# src/optimizers.py — SGD.update()
for key in params:                         # 47행: W1 · b1 · W2 · b2를 차례로
    params[key] -= self.lr * grads[key]    # 48행: 제자리(in-place)에서 lr × 기울기를 뺌
```

<img src="docs/presentation/assets/slide4_update_matrix_light.svg" alt="params[key] -= self.lr * grads[key]를 entry끼리 계산한 그림 (η = lr = 0.1). W1: [0.5] − 0.1 × [1.0] = [0.40], 기울기 + → 작아짐. b1: [0] − 0.1 × [0.5] = [−0.05], + → 작아짐. W2: [0, 1] − 0.1 × [−0.5, +0.5] = [0.05, 0.95], entry 0은 기울기 − → 커짐, entry 1은 + → 작아짐. b2: [0, −1] − 0.1 × [−0.5, +0.5] = [0.05, −1.05], entry 0 − → 커짐, entry 1 + → 작아짐. 같은 자리끼리 빼므로 기울기는 가중치와 모양이 같아야 한다 — 3장의 Xᵀ @ dout이 (784, 128) = W1 모양을 만든 이유. -= 는 제자리(in-place) 갱신: Affine 계층이 params와 같은 배열을 함께 쓰므로 다음 순전파에 바로 반영된다. params[key] = params[key] - self.lr * grads[key] 처럼 새 배열을 대입하면 계층은 옛 배열을 계속 본다 (optimizers.py 42행)." width="830">

### ② 확인 — 같은 이미지 $`X=[[2]]`$로 다시 순전파

```math
\begin{aligned}
h &= 2\times\mathbf{0.40}+(\mathbf{-0.05}) = 0.75 \qquad A = \max(0,\,0.75) = 0.75 \\
S &= 0.75\times[\mathbf{0.05},\,\mathbf{0.95}] + [\mathbf{0.05},\,\mathbf{-1.05}] = [0.0875,\,-0.3375] \\
P_0 &= \frac{e^{0.0875}}{e^{0.0875}+e^{-0.3375}} \approx 0.605 \qquad L = -\ln 0.605 \approx 0.503
\end{aligned}
```

| 같은 이미지 · 정답 클래스 `0` | 갱신 전 (3장) | 갱신 후 |
|---|---:|---:|
| 은닉 출력 $`A`$ | $`1.0`$ | $`0.75`$ |
| 점수 $`S`$ | $`[0,\;0]`$ | $`[0.0875,\;-0.3375]`$ |
| 정답 확률 $`P_0`$ | $`0.5`$ | $`\mathbf{0.605}`$ ↑ |
| 손실 $`L`$ | $`0.6931`$ | $`\mathbf{0.503}`$ ↓ |

### ③ 실제 학습 — 이 한 사이클을 미니배치마다 반복한다

<img src="docs/presentation/assets/slide4_cycle_light.svg" alt="src/training.py — 미니배치 하나마다 네 단계. ① 순전파 69행 logits = model.forward(x_batch, train=True): 각 계층이 입력 · mask를 자기 객체에 저장. ② 손실 72행 loss = criterion.forward(logits, y_batch): 숫자 하나 반환 + 확률 · 정답 저장. ③ 역전파 74행 model.backward(criterion.backward()): 저장값을 거꾸로 읽어 grads 계산. ④ 갱신 76행 optimizer.update(model.params, model.grads): params -= 0.1 × grads (optimizers.py 48행). 다음 미니배치로 반복 — 갱신된 가중치로 다시 ① 순전파. 60,000장 ÷ 128 = 469 미니배치 × 10 에포크 = 4,690번 갱신." width="830">

```python
# src/training.py — train()
# 63행: 전체 데이터를 epochs = 10번 반복
for epoch in range(epochs):
    # 66행: 섞은 뒤 batch_size = 128장씩 꺼냄
    for x_batch, y_batch in iterate_minibatches(x_train, y_train, batch_size, rng=rng):
        logits = model.forward(x_batch, train=True)    # 69행: ① 순전파 · 저장
        loss = criterion.forward(logits, y_batch)      # 72행: ② 손실 · 확률과 정답 저장
        model.backward(criterion.backward())           # 74행: ③ 역전파 · 저장값 읽기
        optimizer.update(model.params, model.grads)    # 76행: ④ 갱신
```

```math
\left\lceil \frac{60{,}000}{128} \right\rceil = 469\ \text{미니배치} \qquad 469 \times 10\ \text{에포크} = 4{,}690\ \text{번 갱신}
```

<sub>469번째 미니배치는 남은 96장(60,000 − 128 × 468)이다 — `src/training.py` 34 ~ 36행이 마지막 조각도 버리지 않는다. 참고: 『밑바닥부터 시작하는 딥러닝 1』 4.4.1절(경사법), 6.1.2절(확률적 경사 하강법 SGD)</sub>
