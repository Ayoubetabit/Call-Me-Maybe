def string_sculptor(text: str) -> str:
    l = []
    c = 0
    for e in text:
        if e.isalpha() or e == " ":
            c += 1
            if c % 2 == 0:
                l += [e.upper()]
            else:
                l += [e.lower()]
        else:
            l+= [e.lower()]
    return "".join(l)

print(string_sculptor("hello"))

print(string_sculptor("Hello World"))

print(string_sculptor("aBc123def"))

print(string_sculptor("Python3.9!"))

print(string_sculptor(""))


