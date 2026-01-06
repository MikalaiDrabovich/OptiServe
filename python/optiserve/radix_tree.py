from typing import List, Dict, Optional, Any

class RadixNode:
    def __init__(self):
        self.children: Dict[int, RadixNode] = {}
        self.page_id: Optional[int] = None

class RadixTree:
    """
    Trie (Prefix Tree) to track prompt history.
    Each node represents a token and potentially maps to a KV cache page.
    """
    def __init__(self):
        self.root = RadixNode()

    def insert(self, tokens: List[int], page_ids: List[int]):
        """
        Inserts a sequence of tokens and their corresponding page assignments.
        """
        node = self.root
        for i, token in enumerate(tokens):
            if token not in node.children:
                node.children[token] = RadixNode()
            node = node.children[token]
            # In our simplified model, we assume 1 token = 1 page or similar
            # Realistically, pages represent blocks of tokens.
            if i < len(page_ids):
                node.page_id = page_ids[i]

    def match_prefix(self, tokens: List[int]) -> List[int]:
        """
        Traverse the tree with a prompt and return the list of page_ids we already have.
        """
        matched_pages = []
        node = self.root
        for token in tokens:
            if token in node.children:
                node = node.children[token]
                if node.page_id is not None:
                    matched_pages.append(node.page_id)
            else:
                break
        return matched_pages
