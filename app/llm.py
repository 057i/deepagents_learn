import os

from dotenv import load_dotenv, find_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(find_dotenv())
llm = init_chat_model(model=os.getenv("MODEL_NAME"),
                      api_key=os.getenv("MODEL_API_KEY"),
                      base_url=os.getenv("MODEL_BASE_URL")
                      )
