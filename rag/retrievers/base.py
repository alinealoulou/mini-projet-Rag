class BaseRetriever:
    name = "base"

    def retrieve(self, question, k):
        raise NotImplementedError
