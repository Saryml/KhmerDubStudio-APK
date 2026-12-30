from pythonforandroid.recipe import PythonRecipe


class AiohttpRecipe(PythonRecipe):
    version = "3.14.5"
    url = "https://pypi.python.org/packages/source/a/aiohttp/aiohttp-{version}.tar.gz"
    depends = ["python3", "setuptools"]
    call_hostpython_via_targetpython = False
    install_in_hostpython = False


recipe = AiohttpRecipe()
