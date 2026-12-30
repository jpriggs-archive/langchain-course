import getpass
import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # Load environment variables from .env file


def main():
    if "GOOGLE_API_KEY" not in os.environ:
        os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google AI API key: ")

    information = """
    Kylie Kristen Jenner (born August 10, 1997)[3] is an American media personality, socialite, and businesswoman. She starred in the E! reality television series Keeping Up with the Kardashians from 2007 to 2021 and the Hulu reality television series The Kardashians starting in 2022. She is the founder and owner of the cosmetics company Kylie Cosmetics. Jenner is the fifth-most-followed person on Instagram.

In 2012, at age 14, Jenner and her sister Kendall collaborated with the clothing brand PacSun to create a clothing line called Kendall & Kylie. In 2015, Jenner launched her own cosmetics line called Kylie Lip Kits, which was renamed Kylie Cosmetics the following year.[4]

Jenner has been an influential figure in pop culture since the mid-2010s. In 2014 and 2015, Time magazine included the Jenner sisters on its list of the most influential teenagers in the world, citing their considerable influence among youth on social media.[5][6] In 2017, Jenner was placed on the Forbes Celebrity 100 list, making her the youngest person to be featured on the list.[7] Jenner also starred in her own spin-off series, Life of Kylie, which premiered in 2017.[8] That year, she was selected for the Forbes 30 under 30 list in the Retail & Ecommerce category. In 2022, she was selected for the Forbes 30 under 30 Hall of Fame.[9]

In 2019, Forbes estimated Jenner's net worth at $1 billion and called her the world's youngest self-made billionaire at age 21.[10][11] Forbes later retracted the statement, writing that Jenner "likely forged" tax returns to create the impression that she was a billionaire.[12][13][14][15]
    """
    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary of the person in 2-3 sentences.
    2. 2 interesting facts about the person.
    """
    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    chain = summary_prompt_template | llm
    response = chain.invoke({"information": information})
    print(response.content[0]["text"])


if __name__ == "__main__":
    main()
