"""Build the V6 index from the same restored dialogues and JPEG bins as V4."""

from tools.data import build_spar_v4


def build(data, root, workers):
    return build_spar_v4.build(data, root, workers, version="v6")


def main():
    build_spar_v4.main(version="v6")


if __name__ == "__main__":
    main()
