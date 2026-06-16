from pydantic import BaseModel


class ToolsRepo(BaseModel):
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

    @staticmethod
    def string_auto_complete(chunk: str, string: str, trigger: bool) -> str:
        if trigger:
            idx = string.find(chunk)
            if idx == -1:
                return ""
            if idx < len(string) - 1:
                idx += 1
        else:
            case1 = "'" + chunk
            case2 = "\"" + chunk
            idx = string.find(case1)
            if idx == -1:
                idx = string.find(case2)
            if idx == -1:
                return ""
        str_start = string[idx + 1:]
        res = ""
        for e in str_start:
            if e == "\"" or e == "'":
                break
            res += e
        return res
