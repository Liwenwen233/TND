import nbformat as nbf
from nbclient import NotebookClient


NOTEBOOK_PATH = "Part1.ipynb"

with open("Part1.py", "r", encoding="utf-8") as file:
    part1_code = file.read()

definitions_code = part1_code.split('if __name__ == "__main__":')[0].rstrip()
definitions_code = definitions_code.replace("import matplotlib\n\nmatplotlib.use(\"Agg\")\n", "")
definitions_code = definitions_code.replace(
    "    fig.savefig(output_path, dpi=200)\n    plt.close(fig)",
    "    plt.show()",
)
definitions_code = definitions_code.replace(
    "    print(f\"  saved plot: {case['output']}\")\n",
    "",
)
definitions_code = definitions_code.replace(
    "def plot_timeseries(t, y, title, output_path):",
    "def plot_timeseries(t, y, title):",
)
definitions_code = definitions_code.replace(
    "    plot_timeseries(t, y, case[\"title\"], case[\"output\"])",
    "    plot_timeseries(t, y, case[\"title\"])",
)
definitions_code = definitions_code.replace(
    '        "output": "part1_problem1_timeseries.png",\n',
    "",
)
definitions_code = definitions_code.replace(
    '        "output": "part1_problem2_timeseries.png",\n',
    "",
)
definitions_code = definitions_code.replace(
    '        "output": "part1_problem3_timeseries.png",\n',
    "",
)
definitions_code = definitions_code.replace(
    '        "output": "part1_problem4_timeseries.png",\n',
    "",
)
definitions_code = definitions_code.replace(
    '        "output": "part1_problem5_timeseries.png",\n',
    "",
)

problem_cells = [
    ("Part 1, Problem 1", "problem_1()"),
    ("Part 1, Problem 2", "problem_2()"),
    ("Part 1, Problem 3", "problem_3()"),
    ("Part 1, Problem 4", "problem_4()"),
    ("Part 1, Problem 5", "problem_5()"),
]

cells = [
    nbf.v4.new_markdown_cell("# Part 1: Simulation of the Hodgkin-Huxley Neuron Model"),
    nbf.v4.new_code_cell(definitions_code),
]

for heading, call in problem_cells:
    cells.append(nbf.v4.new_markdown_cell(f"## {heading}"))
    cells.append(nbf.v4.new_code_cell(call))

nb = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
)

client = NotebookClient(nb, timeout=180, kernel_name="python3")
client.execute()
nbf.write(nb, NOTEBOOK_PATH)
print(f"Wrote executed notebook to {NOTEBOOK_PATH}")
