"""Entry point: python app.py"""

import os

from taipy.gui import Gui

from pages import model_evaluation, overview, shap_explanation

NAVIGATION = [
    ("/soc_cards", "Карточки SOC"),
    ("/model", "Инференс модели"),
    ("/shap", "SHAP · команда 9"),
]

ROOT_PAGE = """
<|navbar|lov={NAVIGATION}|>
<|content|>
"""

PAGES = {
    "/": ROOT_PAGE,
    "soc_cards": overview.page,
    "model": model_evaluation.page,
    "shap": shap_explanation.page,
}

# Created at module level so Taipy can resolve page variables such as NAVIGATION.
gui = Gui(pages=PAGES)


def main() -> None:
    gui.run(
        title="SOC Analytics — команда 9",
        host="127.0.0.1",
        port=int(os.environ.get("SOC_PORT", "5011")),
        dark_mode=False,
        margin="0.4rem",
        watermark="",
        use_reloader=False,
        time_zone="Europe/Moscow",
        run_browser=os.environ.get("SOC_NO_BROWSER") != "1",
    )


if __name__ == "__main__":
    main()
