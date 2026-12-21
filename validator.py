
import re

def validate_evidence(response, text, matches=None):

    sources = [text]

    if matches:
        sources.extend(
            match["reflection"]
            for match in matches
        )

    quotes = re.findall(r'"([^"\n]+)"', response)

    invalid_quotes = []

    for quote in quotes:

        if not any(
            quote in source
            for source in sources
        ):
            invalid_quotes.append(quote)

    return {
        "valid": len(invalid_quotes) == 0,
        "quotes_checked": len(quotes),
        "invalid_quotes": invalid_quotes
    }


if __name__ == "__main__":

    reflection = (
        "I felt nervous before my presentation "
        "but proud after completing it."
    )

    response = 'The writer said "but nervous".'

    result = validate_evidence(
        response,
        reflection
    )

    print(result)
