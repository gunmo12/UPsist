# UPsist 서버

[통합 서버 노트북](UPsist_Colab_Server.ipynb)은 모델과 API를 함께 실행합니다. Colab에서 GPU 런타임을 선택하고 안내에 따라 셀을 위에서부터 실행합니다. 개인용 접근 토큰은 노트북에 직접 저장하지 마세요.

[Drive 버전](UPsist_Colab_Drive_Server.ipynb)은 Google Drive를 이용합니다. [모델 전용 버전](UPsist_Colab_Model_Only.ipynb)을 사용하면 앱 요청을 처리하는 API 서버를 따로 준비해야 합니다.

- 통합 서버 진입점은 `app/main.py`입니다.
- 서버를 분리할 때는 `app/api_server.py`와 `app/model_server.py`를 사용합니다.
- 서버 코드를 수정한 뒤에는 이 폴더에서 가상환경을 활성화하고 `python scripts/build_colab_bundle.py`와 `python scripts/build_split_notebook.py`를 실행하면 노트북에 포함된 코드를 갱신할 수 있습니다.

모델 가중치와 개인 인증 정보는 포함하지 않았습니다. Colab 세션이 종료되면 해당 세션에서 실행한 서버도 중단됩니다.
