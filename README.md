# rokey_cobot3
조장: 최은정

## 팀원 소개

| 사진 | 이름 | 소개 |
| :---: | :---: | :---: |
| <img src="assets/image/robot-hello.svg" width="20" /> | 최은정 | 안녕! |
| <img src="assets/image/robot-love.svg" width="20" /> | 하상협 | 사랑해 |
| <img src="assets/image/robot-sleepy.svg" width="20" /> | 정우현 | 졸려... |
| <img src="assets/image/robot-excited.svg" width="20" /> | 유지환 | 신난다! |
| <img src="assets/image/robot-low-battery.svg" width="20" /> | 류병옥 | 방전됨 |

## USD 에셋 검색 (USD Search)

자연어로 시뮬레이션에 필요한 USD 에셋(로봇, 소품, 환경 등)을 검색하는 도구입니다.
[NVIDIA Omniverse USD Search](https://github.com/NVIDIA-Omniverse/usd-search)의 호스팅 데모 엔드포인트를 사용하며, 별도 설치나 GPU 없이 바로 쓸 수 있습니다.

```bash
python3 tools/usd_search.py "6 axis collaborative robot arm"
python3 tools/usd_search.py "warehouse forklift" --limit 10
```

검색 결과로 나오는 URL은 NVIDIA의 공개 샘플 에셋(Isaac/SimReady 등) S3 경로이며, 바로 다운로드해서 Isaac Sim 등에서 사용할 수 있습니다.

### 웹 UI로 검색하기

브라우저에서 검색창으로 쓰고 싶으면 로컬 웹 서버를 띄우세요:

```bash
python3 tools/usd_search_ui.py
```

그 다음 http://localhost:8765/ 에 접속하면 검색창과 결과 목록(이름, 경로, 다운로드 URL)이 나옵니다. "옵션"을 펼치면 결과 개수, 파일 확장자 필터, API 엔드포인트(호스팅 데모 대신 로컬 서버 등)를 그때그때 바꿀 수 있습니다. 포트를 바꾸려면 `--port`, 로컬 USD Search 서버를 기본값으로 쓰려면 `--url http://localhost:8080`을 붙이면 됩니다.

자체 USD Search 서버(로컬 Docker/Kubernetes 배포)를 쓰게 되면 `USD_SEARCH_API_URL` 환경변수로 엔드포인트를 바꿀 수 있습니다 (필요시 `USD_SEARCH_API_TOKEN` 또는 `USD_SEARCH_API_USERNAME`/`USD_SEARCH_API_PASSWORD`로 인증).

> 호스팅 데모는 NVIDIA Isaac Sim 6.2 샘플 일부(약 2972개 문서)만 인덱싱되어 있어 검색 범위가 제한적입니다. 전체 공개 에셋 카탈로그를 검색하려면 아래처럼 GPU가 있는 PC에 로컬로 직접 배포하세요.

### GPU PC에 로컬로 배포하기

Linux + NVIDIA GPU(nvidia-container-toolkit 설정 완료)가 있는 PC에서:

```bash
./tools/deploy_usd_search_local.sh
```

NVIDIA [usd-search](https://github.com/NVIDIA-Omniverse/usd-search) 저장소를 `~/usd-search-server`에 clone하고 Docker Compose로 띄워줍니다(기본값: NVIDIA 공개 S3 버킷 `omniverse-content-production` 전체를 인덱싱, GPU로 SigLIP2 임베딩/썸네일 렌더링). 기동 후에는:

```bash
USD_SEARCH_API_URL=http://localhost:8080 python3 tools/usd_search.py "6 axis collaborative robot arm"
```

로 호스팅 데모 대신 이 로컬 서버를 통해 검색할 수 있습니다(전체 카탈로그 대상, 2972개 제한 없음). 인증은 기본 설정에서는 필요 없습니다.

#### GPU PC에서 실행 순서

```bash
# 1. 최초 1회: USD Search 서버 배포 (클론 + docker compose up -d)
./tools/deploy_usd_search_local.sh

# 2. 매번 UI 띄울 때: 로컬 서버를 가리키도록 --url 지정
python3 tools/usd_search_ui.py --url http://localhost:8080
```

이후 브라우저에서 http://localhost:8765/ 에 접속하면 됩니다. 1번은 컨테이너가 계속 떠 있는 동안은 다시 실행할 필요 없고(재부팅 등으로 멈췄을 때만 재실행), 2번은 UI를 쓸 때마다 실행하면 됩니다.

#### 컨테이너 종료 / 재시작

이미지를 다시 빌드할 필요 없이 멈추고 다시 띄우려면:

```bash
./tools/stop_usd_search_local.sh    # 종료 (컨테이너/볼륨 유지)
./tools/start_usd_search_local.sh   # 재시작 (재빌드 없이 빠르게)
```

`deploy_usd_search_local.sh`는 최초 설치나 저장소 업데이트(재빌드 포함)가 필요할 때만 다시 실행하면 됩니다.
