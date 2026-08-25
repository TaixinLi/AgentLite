import wikipedia
from rag import RAGConfig

from agentlite.actions.BaseAction import BaseAction

class WikipediaSearch(BaseAction):
    def __init__(self, mode: str = "web", rag_config: RAGConfig = None) -> None:
        action_name = "Wikipedia_Search"
        self.mode = mode

        if self.mode == "rag":
            from rag import Retriever
            self.retriever = Retriever(
                device=rag_config.device,
                useddim=rag_config.useddim,
                index_path=rag_config.index_path,
                retrieve_model=rag_config.retrieve_model,
                retrieve_ntop_k=rag_config.retrieve_ntop_k,
                retrieve_method=rag_config.retrieve_method,
                retrieve_effort=rag_config.retrieve_effort,
                rerank_model=rag_config.rerank_model,
                rerank_ntop_k=rag_config.rerank_ntop_k,
                rerank_method=rag_config.rerank_method,
            )
            action_desc = "Using this API to search Wiki content using local corpus."
        
        elif self.mode == "web":
            action_desc = "Using this API to search Wiki content using web search."

        params_doc = {"query": "the search string. be simple."}
        super().__init__(
            action_name=action_name, action_desc=action_desc, params_doc=params_doc,
        )

    def __call__(self, query):
        if self.mode == "rag":
            return self.retriever.format_results(query)
        elif self.mode == "web":
            try:
                search_results = wikipedia.search(query, results=1)
            except Exception as e:
                return f"Error occurred while searching: {e}"

            if not search_results:
                return "No results found."
            
            try:
                article = wikipedia.page(search_results[0], auto_suggest=False)
                return article.summary
            except Exception as e:
                return f"No valid Wikipedia page found for query: {query}. Search results: {search_results}"
