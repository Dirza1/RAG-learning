from lib.search_utils import loading_file, seatch_keyword

import argparse



def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            dataset: dict = loading_file()
            results: list = seatch_keyword(dataset,args.query)
            count: int = 1
            for result in results:
                print(f"{count}. {result}")
                count += 1
                if count >5:
                    break
            pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()