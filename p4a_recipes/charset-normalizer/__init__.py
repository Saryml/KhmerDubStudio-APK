from pythonforandroid.recipe import PythonRecipe


class CharsetNormalizerRecipe(PythonRecipe):
    version = '2.1.1'
    url = (
        'https://files.pythonhosted.org/packages/source/c/'
        'charset-normalizer/charset-normalizer-{version}.tar.gz'
    )
    depends = ['setuptools']
    call_hostpython_via_targetpython = False
    install_in_hostpython = False


recipe = CharsetNormalizerRecipe()
