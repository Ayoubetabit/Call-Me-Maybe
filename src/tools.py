class ToolsRepo:
    @staticmethod
    def number_auto_complete(nbr: str, string: str) -> str:
        idx = string.index(nbr)
        str_start = string[idx:]
        res = ""
        for e in str_start:
            if not e.isdigit():
                break
            res += e
        return res
    
    def string_auto_complete(chunk: str, string: str) ->str:
        case1 = "'" + chunk
        case2 = "\"" + chunk
        idx = string.index(case1)
        if not idx:
            idx = string.index(case2)
        str_start = string[idx + 1:]
        res = ""
        for e in str_start:
            if e == "\"" or e == "'":
                break
            res += e
        return res
        
