import pathlib
p=pathlib.Path(r"c:/dev/chakam/app/templates/admin_program_detail.html")
church=pathlib.Path(r"c:/dev/chakam/app/templates/admin_church.html").read_text(encoding="utf-8")
tag=chr(60)+"/header"+chr(62)
head=church[:church.index(tag)+len(tag)]
