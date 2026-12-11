# Development

This comprehensive guide provides detailed instructions to help maintainers effectively develop, test, document, build, and release new versions of `reqadence`.

## Setting up the Development Environment

`reqadence` utilizes [`pixi`](https://pixi.sh/latest/) for managing environments and dependencies, streamlining the setup process. Follow these precise steps to configure your development environment:

1.  **Clone the repository:**
    Begin by obtaining a local copy of the `reqadence` codebase:

    ```bash
    git clone https://github.com/durrantlab/reqadence.git
    cd reqadence
    ```
2.  **Install dependencies:**
    Install all necessary dependencies by running:

    ```bash
    pixi install
    ```
3.  **Activate the development environment:**
    To enter the isolated virtual environment configured specifically for `reqadence` development, execute:

    ```bash
    pixi shell
    ```

You are now fully prepared and equipped to develop `reqadence`.

## Code Formatting and Style Guide

Maintaining consistent style and formatting across the codebase is crucial for readability and maintainability.
`reqadence` employs automated formatting tools configured to enforce standardized style guidelines.
Execute the following command to apply formatting automatically:

```bash
pixi run format
```

This command sequentially runs `black` for Python formatting, `isort` for managing imports, and `markdownlint-cli2` to enforce markdown formatting standards, ensuring your contributions align with project conventions.

## Documentation

`reqadence`'s documentation is built with [Zensical](https://zensical.org/) and `mkdocstrings`.
To locally preview documentation changes, serve the documentation by running:

```bash
pixi run -e docs serve
```

To run a strict production build into `public/`:

```bash
pixi run -e docs docs
```

After starting the dev server, open your web browser and visit [`http://127.0.0.1:8000/`](http://127.0.0.1:8000/) to review changes in real-time.

## Testing

Writing and maintaining tests is essential for ensuring code correctness, reliability, and stability.
Execute `reqadence`'s offline unit tests with:

```bash
pixi run -e dev tests
```

To run live integration tests against the RCSB API:

```bash
pixi run -e dev tests-live
```

Additionally, you can evaluate test coverage to identify untested areas and improve overall reliability by running:

```bash
pixi run -e dev coverage
```

Review the generated coverage reports to address any gaps in testing.

## Building the Package

Prepare `reqadence` for publishing or distribution by building the package.
Execute:

```bash
pixi run build
```

Upon completion, inspect the `dist` directory for the generated distribution files, which are ready for publication.

## Bumping Version

Releasing new versions involves explicitly updating version identifiers.
Always modify the version number consistently in these two critical files:

-   `pyproject.toml`
-   `pixi.toml`

Verify that the updated version numbers match exactly, avoiding discrepancies and potential deployment issues.

## Publishing to PyPI

Once the version number is updated and the package is built, it can be published to PyPI.
Execute:

```bash
pixi run publish
```

For preliminary testing or release candidates, it is highly recommended to publish to TestPyPI first.
Execute:

```bash
pixi run publish-test
```

Publishing to TestPyPI allows you to validate packaging correctness and installation processes without affecting production users.

## Maintenance Best Practices

To maintain high quality and reliability of `reqadence`, adhere to the following best practices:

-   Regularly synchronize your local repository with the main branch to incorporate the latest updates:

    ```bash
    git pull origin main
    ```
-   Frequently review and address open issues and pull requests on GitHub.
-   Clearly document changes in commit messages, issue descriptions, and pull requests.
-   Routinely verify dependencies and update them as necessary to maintain compatibility and security.

Adhering to these guidelines ensures a robust, stable, and continuously improving `reqadence` project.

This expanded documentation guide covers the entire workflow comprehensively, providing clarity and precision for effective `reqadence` project maintenance.
