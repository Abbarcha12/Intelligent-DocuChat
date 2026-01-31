try:
    from langchain_core.runnables import RunnablePassthrough
    print("Import RunnablePassthrough successful")
    from langchain_core.prompts import ChatPromptTemplate
    print("Import ChatPromptTemplate successful")
except ImportError as e:
    print(f"ImportError: {e}")
except Exception as e:
    print(f"Error: {e}")
