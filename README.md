# lệnh chạy pdf, words -> markdown 
python -m src.data_converter
# lệnh chạy tạo vectorstore
python -m src.src/build_vector_db.py

# chạy máy ảo
uvicorn src.api_server:app --host 0.0.0.0 --port 5000
# test api
http://localhost:5000/docs

# tạo và chạy máy ảo
python3.11 -m venv chatbot_env
source chatbot_env/bin/activate