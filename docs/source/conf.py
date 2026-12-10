# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
project = "traiNNer-redux"
copyright = "the-database"
author = "the-database"
release = "1.0.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ["myst_parser", "sphinx_toolbox.sidebar_links", "sphinx_toolbox.github"]

github_username = author
github_repository = project
exclude_patterns = []

# sphinx_toolbox.github (needed by the sidebar's GitHub link) has no
# resolve_any_xref, so MyST warns once per build when it resolves a Markdown
# link. Links still resolve; this hides only that one warning type.
suppress_warnings = ["myst.domains"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_show_sphinx = False

html_context = {
    "display_github": True,  # Add 'Edit on Github' link instead of 'View page source'
    "github_user": author,
    "github_repo": project,
    "github_version": "master",
    "conf_py_path": "/docs/source/",
}

html_theme_options = {
    "style_external_links": True,
}
