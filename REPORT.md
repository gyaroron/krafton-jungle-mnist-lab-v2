# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| — | 프로젝트 팀 | 비공개 | — |



## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (B, 784)
-> Affine 1                   (B, H)
-> ReLU                       (B, H)
-> Affine 2 / logits          (B, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (B, H)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape:
- `dW = x.T @ dout`이 되는 이유:
- `db`를 batch 방향으로 합산하는 이유:
- forward 입력을 저장해야 하는 이유:

### 2.2 ReLU

- forward에서 저장한 mask:
- backward에서 gradient가 0이 되는 위치와 이유:

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
- max-shift를 적용한 이유:
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
- 파라미터를 제자리에서 갱신해야 하는 이유:
- 한 미니배치에서 실행한 네 단계:

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | Affine, ReLU, SoftmaxWithLoss, SGD | 통과 | 값과 shape |
| 초기 loss | 균등 logits 단위 테스트 | `ln(10)` 일치 | 출력층 forward |
| gradient check | `tests/test_gradient_check.py` 포함 | 통과 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 통과 | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `python -m pytest tests/ -q` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101770 |
| 초기 표본 loss | 2.435867 (학습 전 train 표본 128개) |
| 첫 epoch loss | 0.456119 |
| 마지막 epoch loss | 0.090278 |
| 관찰한 정확도 | 테스트 세트 97.05% |
| 실행 시간 | 3.94초 |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| ReLU 마스크 대신 입력 배열을 저장해 backward 테스트에서 기대한 mask를 얻지 못함 | mask와 입력값을 혼동했을 가능성 | 작은 입력 배열에서 0 이하 위치 확인 | `self.mask`에 `(x <= 0)`을 저장해야 함 | 수정 뒤 ReLU Forward 테스트 3개 통과. Backward 테스트는 현재 검증 결과에서 전체 통과 확인 |
| SoftmaxWithLoss Forward 테스트 4개에서 반환값 관련 TypeError | 손실 계산이 아직 구현되지 않았을 가능성 | uniform logits, scalar 반환, 큰 logits, 예측 개선 테스트 | 확률을 저장한 뒤 함수가 끝나 `None`을 반환하고 있었음 | 정답 확률 선택, clip, 음의 로그, 평균 반환 구현 뒤 Forward 테스트 6개 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 1~6장 | Affine, ReLU, SoftmaxWithLoss, 역전파, SGD의 수식과 shape 및 구현 참고 | 작은 배열과 TODO를 확인하며 단계별 적용 | 단위 테스트 36개, gradient check, selfcheck, MNIST baseline 실행 |
| AI 도구 | 역전파, SGD, 학습 루프 구현 지원 | 순전파 구현 및 단위 테스트 | gradient check와 전체 테스트로 결과 확인 |

## 7. 회고


