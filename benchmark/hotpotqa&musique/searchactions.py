import wikipedia
from rag import RAGConfig

from agentlite.actions.BaseAction import BaseAction

class WikipediaSearch(BaseAction):
    def __init__(self, mode: str = "web", rag_config: RAGConfig = None) -> None:
        action_name = "Wikipedia_Search"
        self.mode = mode

        if self.mode == "rag":
            from rag import Retriever
            self.rag_top_k = rag_config.top_k
            self.retriever = Retriever(
                index_path=rag_config.index_path,
                embed_model=rag_config.embed_model,
                embed_dim=rag_config.embed_dim,
                retrieve_method=rag_config.retrieve_method,
                context_mode=rag_config.context_mode,
                top_k=rag_config.top_k,
                device=rag_config.device,
                cache_path=rag_config.cache_path,
                rerank_model=rag_config.rerank_model,
                rerank_top_k=rag_config.rerank_top_k,
                rerank_cache_path=rag_config.rerank_cache_path,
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
            return self.retriever.format_results(query, top_k=self.rag_top_k)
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
