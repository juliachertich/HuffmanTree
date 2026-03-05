"""
Assignment 2 starter code
CSC148, Winter 2025
Instructors: Bogdan Simion, Rutwa Engineer, Marc De Benedetti, Romina Piunno

This code is provided solely for the personal and private use of
students taking the CSC148 course at the University of Toronto.
Copying for purposes other than this use is expressly prohibited.
All forms of distribution of this code, whether as given or with
any changes, are expressly prohibited.

All of the files in this directory and all subdirectories are:
Copyright (c) 2025 Bogdan Simion, Dan Zingaro
"""
from __future__ import annotations

import time

from huffman import HuffmanTree
from utils import *


# ====================
# Functions for compression


def build_frequency_dict(text: bytes) -> dict[int, int]:
    """ Return a dictionary which maps each of the bytes in <text> to its
    frequency.

    >>> d = build_frequency_dict(bytes([65, 66, 67, 66]))
    >>> d == {65: 1, 66: 2, 67: 1}
    True
    >>> build_frequency_dict(b"helloworld")
    {104: 1, 101: 1, 108: 3, 111: 2, 119: 1, 114: 1, 100: 1}
    """
    freq_dct = {}
    # Count occurrences of each byte in text
    for char in text:
        if char in freq_dct:
            freq_dct[char] += 1
        else:
            freq_dct[char] = 1
    return freq_dct


def build_huffman_tree(freq_dict: dict[int, int]) -> HuffmanTree:
    """ Return the Huffman tree corresponding to the frequency dictionary
    <freq_dict>.

    Precondition: freq_dict is not empty.

    >>> freq = {2: 6, 3: 4}
    >>> t = build_huffman_tree(freq)
    >>> result = HuffmanTree(None, HuffmanTree(3), HuffmanTree(2))
    >>> t == result
    True
    >>> freq = {2: 6, 3: 4, 7: 5}
    >>> t = build_huffman_tree(freq)
    >>> result = HuffmanTree(None, HuffmanTree(2), \
                             HuffmanTree(None, HuffmanTree(3), HuffmanTree(7)))
    >>> t == result
    True
    >>> import random
    >>> symbol = random.randint(0,255)
    >>> freq = {symbol: 6}
    >>> t = build_huffman_tree(freq)
    >>> any_valid_byte_other_than_symbol = (symbol + 1) % 256
    >>> dummy_tree = HuffmanTree(any_valid_byte_other_than_symbol)
    >>> result = HuffmanTree(None, HuffmanTree(symbol), dummy_tree)
    >>> t.left == result.left or t.right == result.left
    True
    """
    temp = []
    # Create (frequency, HuffmanTree node) pairs for each symbol
    for symbol, freq in freq_dict.items():
        temp.append((freq, HuffmanTree(symbol)))

    # Sort list by frequency in ascending order
    temp.sort()

    # Handle case where only one symbol in dictionary
    if len(temp) == 1:
        left = temp[0][1]
        # Initialize a dummy tree
        right = HuffmanTree(temp[0][1].symbol + 1)
        return HuffmanTree(None, left, right)

    # Build Huffman tree by merging the two smallest trees
    while len(temp) > 1:
        freq1, tree1 = temp[0]
        freq2, tree2 = temp[1]

        temp = temp[2:]

        # Create new internal node
        tree = HuffmanTree(None, tree1, tree2)

        # Insert new node back into the list with the sum of the frequencies
        summed_freq = freq1 + freq2
        temp.append((summed_freq, tree))

        # Sort by frequency
        temp.sort()

    return temp[0][1]


def get_codes(tree: HuffmanTree) -> dict[int, str]:
    """ Return a dictionary which maps symbols from the Huffman tree <tree>
    to codes.

    >>> tree = HuffmanTree(None, HuffmanTree(3), HuffmanTree(2))
    >>> d = get_codes(tree)
    >>> d == {3: "0", 2: "1"}
    True
    >>> tree = build_huffman_tree(build_frequency_dict(b'helloworld'))
    >>> get_codes(tree)\
        #doctest: +NORMALIZE_WHITESPACE
    {104: '000', 101: '001', 119: '010', 114: '011', \
    108: '10', 100: '110', 111: '111'}
    """
    dct = {}

    def calculate_path(node: HuffmanTree, current_path: str = '') -> None:
        """ Recursively compute the path in Huffman tree <node>,
        storing the path for each symbol in <current_path>, adding each symbol
        to <dct>.
        """
        # Iterate till node is a leaf, store its symbol and corresponding path
        if node.left is None and node.right is None:
            if node.symbol is not None:
                dct[node.symbol] = current_path

        # Left branch adds '0' to the path
        if node.left is not None:
            calculate_path(node.left, current_path + '0')

        # Right branch adds '1' to the path
        if node.right is not None:
            calculate_path(node.right, current_path + '1')

    calculate_path(tree)
    return dct


def number_nodes(tree: HuffmanTree) -> None:
    """ Number internal nodes in <tree> according to postorder traversal. The
    numbering starts at 0.

    >>> left = HuffmanTree(None, HuffmanTree(3), HuffmanTree(2))
    >>> right = HuffmanTree(None, HuffmanTree(9), HuffmanTree(10))
    >>> tree = HuffmanTree(None, left, right)
    >>> number_nodes(tree)
    >>> tree.left.number
    0
    >>> tree.right.number
    1
    >>> tree.number
    2
    """
    # Initialize the numbering at 0 in a list to be accessed in recursive calls
    count = [0]

    def postorder_visit(node: HuffmanTree) -> None:
        """ Recursively traverse the Huffman tree <node> in postorder
        (left → right → root) and assign numbers to internal nodes.
        """
        # Postorder traversal (left → right → root)
        if node is None:
            return
        postorder_visit(node.left)
        postorder_visit(node.right)

        # Assign number to internal node
        if node.symbol is None:
            node.number = count[0]
            count[0] += 1

    postorder_visit(tree)


def avg_length(tree: HuffmanTree, freq_dict: dict[int, int]) -> float:
    """ Return the average number of bits required per symbol, to compress the
    text made of the symbols and frequencies in <freq_dict>, using the Huffman
    tree <tree>.

    The average number of bits = the weighted sum of the length of each symbol
    (where the weights are given by the symbol's frequencies), divided by the
    total of all symbol frequencies.

    >>> freq = {3: 2, 2: 7, 9: 1}
    >>> left = HuffmanTree(None, HuffmanTree(3), HuffmanTree(2))
    >>> right = HuffmanTree(9)
    >>> tree = HuffmanTree(None, left, right)
    >>> avg_length(tree, freq)  # (2*2 + 7*2 + 1*1) / (2 + 7 + 1)
    1.9
    """
    sum_freq = 0
    # Calculated the sum of each frequency
    for freq in freq_dict.values():
        sum_freq += freq
    weighted_sum = 0

    dct = {}

    def calculate_path(node: HuffmanTree, current_path: str = '') -> None:
        """ Recursively compute the path in Huffman tree <node>,
        storing the path for each symbol in <current_path>, adding each symbol
        to <dct>.
        """
        # Left branch adds '0' to the path
        if node.left is not None:
            calculate_path(node.left, current_path + '0')
        # Right branch adds '1' to the path
        if node.right is not None:
            calculate_path(node.right, current_path + '1')

        # Store symbol with its corresponding path
        if node.symbol is not None:
            dct[node.symbol] = current_path

    calculate_path(tree)

    # Iterate through the items in dct and calculate the weighted sum
    for symbol, f in dct.items():
        weighted_sum += len(f) * freq_dict.get(symbol)

    return weighted_sum / sum_freq


def compress_bytes(text: bytes, codes: dict[int, str]) -> bytes:
    """ Return the compressed form of <text>, using the mapping from <codes>
    for each symbol.
    >>> d = {0: "0", 1: "10", 2: "11"}
    >>> text = bytes([1, 2, 1, 0])
    >>> result = compress_bytes(text, d)
    >>> result == bytes([184])
    True
    >>> [byte_to_bits(byte) for byte in result]
    ['10111000']
    >>> text = bytes([1, 2, 1, 0, 2])
    >>> result = compress_bytes(text, d)
    >>> [byte_to_bits(byte) for byte in result]
    ['10111001', '10000000']
    """
    # Return text as is if no codes provided
    if codes is None:
        return text

    bit_string = ''
    result = []

    # Iterate through each bit in text and get the corresponding code
    for byte in text:
        bit_string += codes.get(byte)

    # Process bit_string in chunks of 8 bits
    for i in range(0, len(bit_string), 8):
        new_s = bit_string[i: i + 8]
        result.append(bits_to_byte(new_s))

    return bytes(result)


def tree_to_bytes(tree: HuffmanTree) -> bytes:
    """ Return a bytes representation of the Huffman tree <tree>.
    The representation should be based on the postorder traversal of the tree's
    internal nodes, starting from 0.

    Precondition: <tree> has its nodes numbered.
    >>> tree = HuffmanTree(None, HuffmanTree(3, None, None), \
    HuffmanTree(2, None, None))
    >>> number_nodes(tree)
    >>> list(tree_to_bytes(tree))
    [0, 3, 0, 2]
    >>> left = HuffmanTree(None, HuffmanTree(3, None, None), \
    HuffmanTree(2, None, None))
    >>> right = HuffmanTree(5)
    >>> tree = HuffmanTree(None, left, right)
    >>> number_nodes(tree)
    >>> list(tree_to_bytes(tree))
    [0, 3, 0, 2, 1, 0, 0, 5]
    >>> tree = build_huffman_tree(build_frequency_dict(b"helloworld"))
    >>> number_nodes(tree)
    >>> list(tree_to_bytes(tree))\
            #doctest: +NORMALIZE_WHITESPACE
    [0, 104, 0, 101, 0, 119, 0, 114, 1, 0, 1, 1, 0, 100, 0, 111, 0, 108,\
    1, 3, 1, 2, 1, 4]
    """
    bytes_lst = []

    def postorder_visit(node: HuffmanTree) -> None:
        """
        Recursively traverse through Huffman tree <node> in postorder traversal
        (left → right → root) and store relationship in <bytes_lst>.
        """

        # Post order traversal (left -> right -> root)
        if node is None:
            return
        postorder_visit(node.left)
        postorder_visit(node.right)

        # Check whether node is a leaf or internal node
        if node.symbol is None:
            if node.left.symbol is not None:
                bytes_lst.extend([0, node.left.symbol])  # Leaf node
            else:
                bytes_lst.extend([1, node.left.number])  # Internal node
            if node.right.symbol is not None:
                bytes_lst.extend([0, node.right.symbol])  # Leaf node
            else:
                bytes_lst.extend([1, node.right.number])  # Internal node

    postorder_visit(tree)
    return bytes(bytes_lst)


def compress_file(in_file: str, out_file: str) -> None:
    """ Compress contents of the file <in_file> and store results in <out_file>.
    Both <in_file> and <out_file> are string objects representing the names of
    the input and output files.

    Precondition: The contents of the file <in_file> are not empty.
    """
    with open(in_file, "rb") as f1:
        text = f1.read()
    freq = build_frequency_dict(text)
    tree = build_huffman_tree(freq)
    codes = get_codes(tree)
    number_nodes(tree)
    print("Bits per symbol:", avg_length(tree, freq))
    result = (tree.num_nodes_to_bytes() + tree_to_bytes(tree)
              + int32_to_bytes(len(text)))
    result += compress_bytes(text, codes)
    with open(out_file, "wb") as f2:
        f2.write(result)


# ====================
# Functions for decompression

def generate_tree_general(node_lst: list[ReadNode],
                          root_index: int) -> HuffmanTree:
    """ Return the Huffman tree corresponding to node_lst[root_index].
    The function assumes nothing about the order of the tree nodes in the list.

    >>> lst = [ReadNode(0, 5, 0, 7), ReadNode(0, 10, 0, 12), \
    ReadNode(1, 1, 1, 0)]
    >>> generate_tree_general(lst, 2)
    HuffmanTree(None, HuffmanTree(None, HuffmanTree(10, None, None), \
HuffmanTree(12, None, None)), \
HuffmanTree(None, HuffmanTree(5, None, None), HuffmanTree(7, None, None)))
    """
    tree_lst = []
    left = None
    right = None

    # Iterate through every index in node_lst
    for i in range(root_index + 1):
        curr_tree = node_lst[i]
        # If the left type is 0, then it is a leaf node
        if curr_tree.l_type == 0:
            left = HuffmanTree(curr_tree.l_data, None, None)

        # If the right type is 0, then it is a leaf node
        if curr_tree.r_type == 0:
            right = HuffmanTree(curr_tree.r_data, None, None)

        # If either left or right type is 1, indicating an internal node
        elif curr_tree.l_type == 1 or curr_tree.r_type == 1:
            # Pop trees from tree_lst to be merged
            left = tree_lst.pop()  # The first pop indicates the left subtree
            right = tree_lst.pop()

        # Create the Huffman tree and append it to the list of trees
        tree = HuffmanTree(None, left, right)
        tree_lst.append(tree)

    return tree_lst[0]


def generate_tree_postorder(node_lst: list[ReadNode],
                            root_index: int) -> HuffmanTree:
    """ Return the Huffman tree corresponding to node_lst[root_index].
    The function assumes that the list represents a tree in postorder.

    >>> lst = [ReadNode(0, 5, 0, 7), ReadNode(0, 10, 0, 12), \
    ReadNode(1, 0, 1, 0)]
    >>> generate_tree_postorder(lst, 2)
    HuffmanTree(None, HuffmanTree(None, HuffmanTree(5, None, None), \
HuffmanTree(7, None, None)), \
HuffmanTree(None, HuffmanTree(10, None, None), HuffmanTree(12, None, None)))
    """
    tree_lst = []
    left = None
    right = None

    # Iterate through every index in node_lst
    for i in range(root_index + 1):
        curr_tree = node_lst[i]

        # If the left type is 0, then it is a leaf node
        if curr_tree.l_type == 0:
            left = HuffmanTree(curr_tree.l_data, None, None)

        # If the right type is 0, then it is a leaf node
        if curr_tree.r_type == 0:
            right = HuffmanTree(curr_tree.r_data, None, None)

        # If either left or right type is 1, indicating an internal node
        elif curr_tree.l_type == 1 or curr_tree.r_type == 1:
            # Pop trees from tree_lst to be merged
            right = tree_lst.pop()  # The first pop indicates the right subtree
            left = tree_lst.pop()

        # Create the Huffman tree and append it to the list of trees
        tree = HuffmanTree(None, left, right)
        tree_lst.append(tree)

    return tree_lst[0]


def decompress_bytes(tree: HuffmanTree, text: bytes, size: int) -> bytes:
    """ Use Huffman tree <tree> to decompress <size> bytes from <text>.

    >>> tree = build_huffman_tree(build_frequency_dict(b'helloworld'))
    >>> number_nodes(tree)
    >>> decompress_bytes(tree, \
             compress_bytes(b'helloworld', get_codes(tree)), len(b'helloworld'))
    b'helloworld'
    """
    result = []
    bit_string = ''
    curr = tree
    curr_size = 0
    # Extract each bit from text and add to bit_string
    for t in text:
        bit_string += byte_to_bits(t)

    for bit in bit_string:
        # Check the current size of the bytes is less than required size
        if curr_size < size:
            # If the bit is a '0', that means traverse to the left branch
            if bit == '0':
                curr = curr.left
            # Otherwise, traverse to the right branch
            else:
                curr = curr.right
            # Once reached the leaf node, add the symbol to result list
            if curr.left is None and curr.right is None:
                result.append(curr.symbol)
                # Increment by one to continue traversal
                curr_size += 1
                # Reset curr to initial Huffman tree
                curr = tree

    return bytes(result)


def decompress_file(in_file: str, out_file: str) -> None:
    """ Decompress contents of <in_file> and store results in <out_file>.
    Both <in_file> and <out_file> are string objects representing the names of
    the input and output files.

    Precondition: The contents of the file <in_file> are not empty.
    """
    with open(in_file, "rb") as f:
        num_nodes = f.read(1)[0]
        buf = f.read(num_nodes * 4)
        node_lst = bytes_to_nodes(buf)
        # use generate_tree_general or generate_tree_postorder here
        tree = generate_tree_general(node_lst, num_nodes - 1)
        size = bytes_to_int(f.read(4))
        with open(out_file, "wb") as g:
            text = f.read()
            g.write(decompress_bytes(tree, text, size))


# ====================
# Other functions

def improve_tree(tree: HuffmanTree, freq_dict: dict[int, int]) -> None:
    """ Improve the tree <tree> as much as possible, without changing its shape,
    by swapping nodes. The improvements are with respect to the dictionary of
    symbol frequencies <freq_dict>.

    >>> left = HuffmanTree(None, HuffmanTree(99, None, None), \
    HuffmanTree(100, None, None))
    >>> right = HuffmanTree(None, HuffmanTree(101, None, None), \
    HuffmanTree(None, HuffmanTree(97, None, None), HuffmanTree(98, None, None)))
    >>> tree = HuffmanTree(None, left, right)
    >>> freq = {97: 26, 98: 23, 99: 20, 100: 16, 101: 15}
    >>> avg_length(tree, freq)
    2.49
    >>> improve_tree(tree, freq)
    >>> avg_length(tree, freq)
    2.31
    """
    lst_of_nodes = []

    def postorder_visit(node: HuffmanTree) -> None:
        """ Recursively traverse through Huffman tree <node> in
        postorder traversal (left → right → root)
        and collect all leaf nodes in <lst_of_nodes>.
        """
        # Postorder traversal
        if node is None:
            return

        postorder_visit(node.left)
        postorder_visit(node.right)

        # Collect leaf nodes
        if node.symbol is not None:
            lst_of_nodes.append(node)

    postorder_visit(tree)

    # Sort symbols based on their frequencies in descending order
    # https://www.geeksforgeeks.org/python-sort-python-dictionaries-by-key-or-value/
    sorted_symbols = sorted(freq_dict.keys(),
                            key=lambda symbol: freq_dict[symbol], reverse=True)

    # Assign new symbols to leaf nodes based on the sorted_symbols order
    for i in range(len(sorted_symbols)):
        new_symbol = sorted_symbols[i]
        curr_node = lst_of_nodes[i]
        # Update the node's symbol
        curr_node.symbol = new_symbol


if __name__ == "__main__":
    import doctest

    doctest.testmod()

    import python_ta

    python_ta.check_all(config={
        'allowed-io': ['compress_file', 'decompress_file'],
        'allowed-import-modules': [
            'python_ta', 'doctest', 'typing', '__future__',
            'time', 'utils', 'huffman', 'random'
        ],
        'disable': ['W0401']
    })

    mode = input(
        "Press c to compress, d to decompress, or other key to exit: ")
    if mode == "c":
        fname = input("File to compress: ")
        start = time.time()
        compress_file(fname, fname + ".huf")
        print(f"Compressed {fname} in {time.time() - start} seconds.")
    elif mode == "d":
        fname = input("File to decompress: ")
        start = time.time()
        decompress_file(fname, fname + ".orig")
        print(f"Decompressed {fname} in {time.time() - start} seconds.")
