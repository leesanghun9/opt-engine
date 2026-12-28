# V2 기획: rate와 revenue 최적화

## 목표

V1은 "어떤 arm의 성공 확률이 가장 높은가"를 풉니다. V2는 실험마다 지표를 고를 수 있게 합니다.

| 지표 | 예 | 모델 | arm별로 필요한 데이터 |
| --- | --- | --- | --- |
| conversion (V1) | 가입 여부 | Beta-Bernoulli | 성공, 실패 |
| rate | 사용자당 클릭 수 | Gamma-Poisson | 이벤트 수, 노출량 |
| revenue per user | 사용자당 매출 | Beta × Gamma | 노출 수, 전환 수, 매출 합, 매출 제곱합 |

"rate"는 V1의 성공률과 다른 **노출당 발생 횟수**로 해석했습니다.

환자(사용자)마다 posterior에서 샘플링해 배정하는 V1 구조는 그대로이고, 모델만 교체합니다.

## 모델

사전분포의 rate 파라미터는 `b`로 적습니다. Python `random.gammavariate`는 scale(`1/rate`)을 받으므로 변환이 필요합니다.

### Rate (Gamma-Poisson)

- posterior: `λ ~ Gamma(a0 + Σ이벤트, rate = b0 + Σ노출)`
- score: 샘플한 `λ`

### Revenue (두 단계)

매출은 대부분 0이고 일부만 큰 값이라서 둘로 나눕니다.

1. 전환 확률: `p ~ Beta(1 + 전환, 1 + 미전환)` (V1 그대로)
2. 전환 1건의 금액: `X ~ Gamma(k, rate = θ)`, `θ ~ Gamma(a0 + n·k, rate = b0 + ΣX)` (`n`은 전환 수)
3. score: `p × k / θ`

- `k`는 고정값입니다. 전체 arm의 데이터로 `평균² / 분산`을 추정합니다(제곱합이 필요한 이유). 데이터가 없으면 `k = 1`로 시작합니다.
- `a0`, `b0`는 과거 평균 객단가에 맞춰 약하게 설정합니다. 너무 넓은 prior는 초기에 비현실적으로 큰 샘플을 만듭니다.
- 큰 손님 몇 명이 결과를 뒤집을 수 있으므로 금액 상한(예: p99)을 옵션으로 둡니다. 상한을 넘는 매출 차이는 반영되지 않는다는 대가가 있습니다.
- 금액 분포가 Gamma와 크게 다르면(꼬리가 매우 두꺼우면) 시뮬레이션으로 확인한 뒤 다른 모델을 검토합니다.

## 지표 외에 필요한 것

최소 배정 비율(`min_share`)과 오래된 데이터 discount는 V1에 구현했습니다.

| 항목 | 문제 | 방안 |
| --- | --- | --- |
| 지연 전환 | 결제가 며칠 뒤에 발생하면 최근 노출이 실패로 잡힘 | attribution window가 지난 노출일만 반영. V1처럼 날짜별 덮어쓰기 유지 |
| Guardrail | 매출은 오르는데 환불·이탈이 증가 | 보조 지표가 기준을 넘으면 해당 arm 배정 중지 |
| 종료 판단 | 언제 끝낼지 불명확 | 1등일 확률과 expected loss가 기준을 만족하면 알림 |

## 구조 변경

- `RewardModel` 인터페이스: `posterior(stats, prior)`, `sample(posterior, rng)`
- `experiments`: `metric_type`, `attribution_window_days` 추가
- `observations`: `exposures`, `successes`, `events`, `value_sum`, `value_sq_sum`
- `assignments`: 결과 컬럼을 지표별 값(전환, 금액, 횟수)으로 확장
- 외부 서비스로 열 경우 인증, TLS, 배포 환경(Postgres, scheduler)이 선행 조건

## 단계

| 단계 | 내용 | 완료 기준 |
| --- | --- | --- |
| V2.0 | 모델 인터페이스 | V1 테스트 통과 |
| V2.1 | revenue 모델, attribution window | 정답을 아는 시뮬레이션에서 매출 1등 arm으로 수렴 |
| V2.2 | rate 모델, guardrail | 중간에 1등이 바뀌는 시뮬레이션에서 따라감 |
| V3 (후보) | 가격 같은 연속 변수 최적화(Gaussian process 기반 Bayesian optimization), contextual bandit | 별도 기획 |

V1·V2는 정해진 후보 중에서 고르는 **multi-armed bandit**입니다. 후보에 없는 값(예: 최적 가격)을 찾는 것은 V3 범위입니다.

## 결정이 필요한 것

1. 첫 revenue 사용 사례는 무엇이고, 매출은 어떤 단위(사용자, 세션, 주문)로 봅니까?
2. 노출부터 결제까지 보통 며칠 걸립니까?
3. 하루 트래픽은 어느 정도입니까?
