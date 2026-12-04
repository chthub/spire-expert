"""保留旧结构模块的命令行入口；六类预览用 structure.preview。"""

from datagen.knowledge.structure import _legacy

if __name__ == "__main__":
    _legacy().main()
