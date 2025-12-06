import time
from informationRetrieval import InformationRetrieval

# Example data
docs = [
    [["herbivores", "eat", "plant", "typically", "leaves"]],
    [["carnivores", "eat", "meat"]],
    [["deers", "are", "herbivores", "and", "grass", "eaters"]]
]
docIDs = [1, 2, 3]
query = [["eaters", "plant"]]

ir = InformationRetrieval()

start = time.time()  # Start timer

ir.buildIndex(docs, docIDs)
doc_IDs_ordered = ir.rank([query])

end = time.time()    # End timer

print(f"Total IR system runtime: {end - start:.4f} seconds")