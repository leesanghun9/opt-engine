# 배포: Snowflake + Azure Machine Learning

```
원본 스키마 → view(PATIENT_QUEUE, OUTCOMES) → Azure ML job (매일 06:00) → ASSIGNMENTS → TODAY_ACTIONS
```

Azure ML schedule은 pipeline job만 실행하므로([문서](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-schedule-pipeline-job?view=azureml-api-2)),
노트북(`run_daily.ipynb`)은 수동 확인용이고 자동 실행은 `pipeline.yml`이 맡습니다. 둘 다 `opt_engine/batch.py`를 씁니다.

**아직 실제 Snowflake와 Azure에서 실행해 보지 않았습니다.**

## 준비

1. **Snowflake**: `snowflake_setup.sql`의 `MY_DB`와 `SOURCE` 테이블 이름을 바꿔 실행합니다.
   서비스 전용 user를 만들고 key-pair 인증을 등록합니다. role에는 `OPT_ENGINE` schema 사용, temporary table 생성,
   `EXPERIMENTS` 갱신, `ARMS`·view 조회, `ASSIGNMENTS` 조회·입력 권한과 warehouse 사용 권한이 필요합니다.
2. **Key Vault**: private key(PEM, passphrase 없음)를 `snowflake-private-key` secret으로 저장합니다.
3. **Compute**: 평소에 0대로 줄어드는 cluster를 만듭니다.
   ```bash
   az ml compute create -n opt-cluster --type amlcompute --size Standard_DS2_v2 \
     --min-instances 0 --max-instances 1 --identity-type system_assigned
   ```
   이 cluster의 managed identity에 Key Vault의 `Key Vault Secrets User` 역할을 줍니다.
4. `pipeline.yml`의 `<...>` 값을 채웁니다. 시간대와 실행 시각도 확인합니다(기본값: 한국 06:00).

## 실행

```bash
az ml job create --file deploy/pipeline.yml          # 한 번 실행해 확인
az ml schedule create --file deploy/schedule.yml     # 매일 실행 등록
```

(`--resource-group`, `--workspace-name`은 기본값이 없으면 붙입니다.)

## 운영 전 확인

- **원본 데이터 적재 시각**: 06:00 전에 오늘 대상 환자가 들어와 있어야 합니다. 늦으면 0명으로 성공 처리됩니다.
- **실패 알림**: job 실패나 0명 배정을 알려주는 장치는 아직 없습니다.
- **환자 ID**: 가명 ID를 쓰고, 의료정보 처리 요건을 보안 담당자에게 확인합니다.
- job 로그에는 환자 ID를 남기지 않고 인원수만 남깁니다.
- **arm 중단**: `ARMS.active`를 끄면 새 배정이 멈춥니다. 그 arm에 이미 배정된 환자는 `TODAY_ACTIONS`에서 빠지므로 후속 조치를 따로 정해야 합니다.

## V2: 수익 최적화 (`profit`)

`EXPERIMENTS.metric`을 `profit`으로, `expected_revenue`를 성공 1건의 예상 매출로 두고, `ARMS.cost`에 환자당 비용을 넣습니다.
`OUTCOMES` view는 성공마다 `revenue`를 내야 합니다. 비어 있거나 음수인 성공이 있으면 job이 아무것도 쓰지 않고 실패합니다.
이미 만든 테이블은 `snowflake_setup.sql`의 `ALTER TABLE` 문으로 컬럼을 추가합니다.
