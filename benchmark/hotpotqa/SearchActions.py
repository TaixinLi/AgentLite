import os
import wikipedia

from agentlite.actions.BaseAction import BaseAction

class WikipediaSearch(BaseAction):
    def __init__(self) -> None:
        action_name = "Wikipedia_Search"
        action_desc = "Using this API to search Wiki content."
        params_doc = {"query": "the search string. be simple."}

        super().__init__(
            action_name=action_name, action_desc=action_desc, params_doc=params_doc,
        )

    def __call__(self, query):
        try:
            search_results = wikipedia.search(query, results=1)
        except Exception as e:
            return f"Error occurred while searching: {e}"

        if not search_results:
            return "No results found."
        # modified
        try:
            article = wikipedia.page(search_results[0], auto_suggest=False)
            return article.summary
        except Exception as e:
            return f"No valid Wikipedia page found for query: {query}. Search results: {search_results}"
