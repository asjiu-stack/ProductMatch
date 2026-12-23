<p align="center">
  <img src="./assets/portfolio-cover.svg" alt="ProductMatch 프로젝트 표지" width="100%" />
</p>

<p align="center"><strong>상품 제목과 이미지 임베딩을 결합해 같은 상품을 검색하는 실험.</strong></p>
<p align="center">Python · MiniLM · CLIP · FAISS</p>

상품 제목과 이미지를 각각 임베딩으로 변환해 같은 상품을 검색하는 실험입니다. 텍스트와 이미지 유사도를 결합했을 때의 검증 성능을 비교합니다.

## 선정 이유

같은 상품도 판매자가 제목과 사진을 다르게 작성할 수 있습니다. 서로 다른 입력을 결합해 상품 중복 탐지에 도움이 되는지 확인합니다.

## 아키텍처

```mermaid
flowchart TD
    A[상품 제목] --> B[Multilingual MiniLM]
    C[상품 이미지] --> D[CLIP ViT-B-32]
    B --> E[FAISS 유사도 검색]
    D --> F[FAISS 유사도 검색]
    E --> G[후보 합집합과 가중 점수]
    F --> G
    G --> H[임계값 적용 및 F1 평가]
```

## 검증 결과

Shopee Product Matching 학습 데이터 34,250행에서 label_group 기준으로 분리했습니다. 시드 42의 검증 집합은 7,062행입니다. 각 모델은 검증 집합에서 임계값을 선택했습니다.

| 모델 | F1 | 임계값 |
| --- | ---: | ---: |
| 텍스트 MiniLM | 0.6654 | 0.78 |
| 이미지 CLIP | 0.6422 | 0.85 |
| 결합 | 0.7471 | 0.73 |

결합 점수는 텍스트 0.4, 이미지 0.6의 가중 코사인 유사도입니다. 각 검색에서 최대 50개 후보를 사용했습니다. 수치는 [results.csv](results.csv)에 기록했습니다.

## 파일

- [text_baseline.ipynb](text_baseline.ipynb) 원본 텍스트 모델 셀을 보존한 노트북입니다. 공유 크기를 줄이기 위해 실행 출력과 메타데이터를 제거했습니다.
- [clip_match.py](clip_match.py) 텍스트, 이미지, 결합 검색을 실행하는 독립 스크립트입니다.
- [requirements.txt](requirements.txt) 실행 의존성입니다.

## 실행

Kaggle의 [Shopee Product Matching](https://www.kaggle.com/competitions/shopee-product-matching)에서 train.csv와 train_images를 준비합니다. 데이터와 모델 가중치는 저장소에 포함하지 않습니다. 최초 실행에 모델 다운로드가 필요합니다.

```bash
python -m pip install -r requirements.txt
python clip_match.py --data-dir /path/to/shopee --output-dir results
```

스크립트는 임계값별 결과를 results/threshold_results.csv에 저장합니다. 원래 실험과 별도로 정리한 재현용 코드이며 환경과 라이브러리 버전에 따라 결과가 달라질 수 있습니다.

## 기대효과와 확장

텍스트 표기 차이나 이미지 차이가 있는 상품에서 두 신호의 상호 보완성을 살펴볼 수 있습니다. 독립 테스트 분할, 상품군별 평가, 후보 수와 가중치 변화에 따른 비용 및 F1 비교가 다음 과제입니다. 현재 점수는 임계값을 선택한 검증 집합에서 측정했으므로 독립 테스트 성능은 추가 확인이 필요합니다.

## 실행 노트북

[Kaggle ProductMatch](https://www.kaggle.com/code/asjiu0/notebook8c4ce0083c/edit)
