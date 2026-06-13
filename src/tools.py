class ToolsRepo:
    @staticmethod
    def follow_number(nbr: str, string: str) -> str:
        idx = string.index(nbr)
        str_start = string[idx:]
        res = ""
        for e in str_start:
            if not e.isdigit():
                break
            res += e
        return res
