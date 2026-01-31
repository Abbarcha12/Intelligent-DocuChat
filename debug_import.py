try:
    import langchain
    print(f"LangChain version: {langchain.__version__}")
    from langchain.chains import RetrievalQA
    print("Import RetrievalQA successful")
except ImportError as e:
    print(f"ImportError: {e}")
except Exception as e:
    print(f"Error: {e}")
