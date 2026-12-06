#!/usr/bin/env python3
"""Run locally supplied Apple MobileCLIP S0 timm zero-shot ImageNet classifier on S5000 and publish a project classification scoring bundle."""

import argparse
import csv
import functools
import hashlib
import json
import os
import platform
import random
import re
import socket
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODEL_ID = "apple/mobileclip_s0_timm"
MODEL_REVISION = None
MODEL_HASHES = {
    "config.json": "cc489b195c266716ff753a76501968859160ce24424033dcb46fe8bcc23e0061",
    "pytorch_model.bin": "c6c3fd4237d0077d0a0c7ff71043c667d638e5f80c77b6a55a6099578c26ea1e",
    "mobileclip_s0.pt": "809b408eff74f8058843e86a1f92967097d42ba782450e85b8f4867b7f0ca0b7",
}
MODEL_CONFIG = {
    "architecture": "fastvit_mci0",
    "num_classes": 512,
    "input_size": [3, 256, 256],
    "interpolation": "bilinear",
    "crop_mode": "center",
    "resize_shorter_side": 256,
    "mean": [0, 0, 0],
    "std": [1, 1, 1],
    "zero_shot_classes": 1000,
    "prompt_templates": 80,
}
CLASS_NAMES = [
    "tench",
    "goldfish",
    "great white shark",
    "tiger shark",
    "hammerhead shark",
    "electric ray",
    "stingray",
    "rooster",
    "hen",
    "ostrich",
    "brambling",
    "goldfinch",
    "house finch",
    "junco",
    "indigo bunting",
    "American robin",
    "bulbul",
    "jay",
    "magpie",
    "chickadee",
    "American dipper",
    "kite (bird of prey)",
    "bald eagle",
    "vulture",
    "great grey owl",
    "fire salamander",
    "smooth newt",
    "newt",
    "spotted salamander",
    "axolotl",
    "American bullfrog",
    "tree frog",
    "tailed frog",
    "loggerhead sea turtle",
    "leatherback sea turtle",
    "mud turtle",
    "terrapin",
    "box turtle",
    "banded gecko",
    "green iguana",
    "Carolina anole",
    "desert grassland whiptail lizard",
    "agama",
    "frilled-necked lizard",
    "alligator lizard",
    "Gila monster",
    "European green lizard",
    "chameleon",
    "Komodo dragon",
    "Nile crocodile",
    "American alligator",
    "triceratops",
    "worm snake",
    "ring-necked snake",
    "eastern hog-nosed snake",
    "smooth green snake",
    "kingsnake",
    "garter snake",
    "water snake",
    "vine snake",
    "night snake",
    "boa constrictor",
    "African rock python",
    "Indian cobra",
    "green mamba",
    "sea snake",
    "Saharan horned viper",
    "eastern diamondback rattlesnake",
    "sidewinder rattlesnake",
    "trilobite",
    "harvestman",
    "scorpion",
    "yellow garden spider",
    "barn spider",
    "European garden spider",
    "southern black widow",
    "tarantula",
    "wolf spider",
    "tick",
    "centipede",
    "black grouse",
    "ptarmigan",
    "ruffed grouse",
    "prairie grouse",
    "peafowl",
    "quail",
    "partridge",
    "african grey parrot",
    "macaw",
    "sulphur-crested cockatoo",
    "lorikeet",
    "coucal",
    "bee eater",
    "hornbill",
    "hummingbird",
    "jacamar",
    "toucan",
    "duck",
    "red-breasted merganser",
    "goose",
    "black swan",
    "tusker",
    "echidna",
    "platypus",
    "wallaby",
    "koala",
    "wombat",
    "jellyfish",
    "sea anemone",
    "brain coral",
    "flatworm",
    "nematode",
    "conch",
    "snail",
    "slug",
    "sea slug",
    "chiton",
    "chambered nautilus",
    "Dungeness crab",
    "rock crab",
    "fiddler crab",
    "red king crab",
    "American lobster",
    "spiny lobster",
    "crayfish",
    "hermit crab",
    "isopod",
    "white stork",
    "black stork",
    "spoonbill",
    "flamingo",
    "little blue heron",
    "great egret",
    "bittern bird",
    "crane bird",
    "limpkin",
    "common gallinule",
    "American coot",
    "bustard",
    "ruddy turnstone",
    "dunlin",
    "common redshank",
    "dowitcher",
    "oystercatcher",
    "pelican",
    "king penguin",
    "albatross",
    "grey whale",
    "killer whale",
    "dugong",
    "sea lion",
    "Chihuahua",
    "Japanese Chin",
    "Maltese",
    "Pekingese",
    "Shih Tzu",
    "King Charles Spaniel",
    "Papillon",
    "toy terrier",
    "Rhodesian Ridgeback",
    "Afghan Hound",
    "Basset Hound",
    "Beagle",
    "Bloodhound",
    "Bluetick Coonhound",
    "Black and Tan Coonhound",
    "Treeing Walker Coonhound",
    "English foxhound",
    "Redbone Coonhound",
    "borzoi",
    "Irish Wolfhound",
    "Italian Greyhound",
    "Whippet",
    "Ibizan Hound",
    "Norwegian Elkhound",
    "Otterhound",
    "Saluki",
    "Scottish Deerhound",
    "Weimaraner",
    "Staffordshire Bull Terrier",
    "American Staffordshire Terrier",
    "Bedlington Terrier",
    "Border Terrier",
    "Kerry Blue Terrier",
    "Irish Terrier",
    "Norfolk Terrier",
    "Norwich Terrier",
    "Yorkshire Terrier",
    "Wire Fox Terrier",
    "Lakeland Terrier",
    "Sealyham Terrier",
    "Airedale Terrier",
    "Cairn Terrier",
    "Australian Terrier",
    "Dandie Dinmont Terrier",
    "Boston Terrier",
    "Miniature Schnauzer",
    "Giant Schnauzer",
    "Standard Schnauzer",
    "Scottish Terrier",
    "Tibetan Terrier",
    "Australian Silky Terrier",
    "Soft-coated Wheaten Terrier",
    "West Highland White Terrier",
    "Lhasa Apso",
    "Flat-Coated Retriever",
    "Curly-coated Retriever",
    "Golden Retriever",
    "Labrador Retriever",
    "Chesapeake Bay Retriever",
    "German Shorthaired Pointer",
    "Vizsla",
    "English Setter",
    "Irish Setter",
    "Gordon Setter",
    "Brittany dog",
    "Clumber Spaniel",
    "English Springer Spaniel",
    "Welsh Springer Spaniel",
    "Cocker Spaniel",
    "Sussex Spaniel",
    "Irish Water Spaniel",
    "Kuvasz",
    "Schipperke",
    "Groenendael dog",
    "Malinois",
    "Briard",
    "Australian Kelpie",
    "Komondor",
    "Old English Sheepdog",
    "Shetland Sheepdog",
    "collie",
    "Border Collie",
    "Bouvier des Flandres dog",
    "Rottweiler",
    "German Shepherd Dog",
    "Dobermann",
    "Miniature Pinscher",
    "Greater Swiss Mountain Dog",
    "Bernese Mountain Dog",
    "Appenzeller Sennenhund",
    "Entlebucher Sennenhund",
    "Boxer",
    "Bullmastiff",
    "Tibetan Mastiff",
    "French Bulldog",
    "Great Dane",
    "St. Bernard",
    "husky",
    "Alaskan Malamute",
    "Siberian Husky",
    "Dalmatian",
    "Affenpinscher",
    "Basenji",
    "pug",
    "Leonberger",
    "Newfoundland dog",
    "Great Pyrenees dog",
    "Samoyed",
    "Pomeranian",
    "Chow Chow",
    "Keeshond",
    "brussels griffon",
    "Pembroke Welsh Corgi",
    "Cardigan Welsh Corgi",
    "Toy Poodle",
    "Miniature Poodle",
    "Standard Poodle",
    "Mexican hairless dog (xoloitzcuintli)",
    "grey wolf",
    "Alaskan tundra wolf",
    "red wolf or maned wolf",
    "coyote",
    "dingo",
    "dhole",
    "African wild dog",
    "hyena",
    "red fox",
    "kit fox",
    "Arctic fox",
    "grey fox",
    "tabby cat",
    "tiger cat",
    "Persian cat",
    "Siamese cat",
    "Egyptian Mau",
    "cougar",
    "lynx",
    "leopard",
    "snow leopard",
    "jaguar",
    "lion",
    "tiger",
    "cheetah",
    "brown bear",
    "American black bear",
    "polar bear",
    "sloth bear",
    "mongoose",
    "meerkat",
    "tiger beetle",
    "ladybug",
    "ground beetle",
    "longhorn beetle",
    "leaf beetle",
    "dung beetle",
    "rhinoceros beetle",
    "weevil",
    "fly",
    "bee",
    "ant",
    "grasshopper",
    "cricket insect",
    "stick insect",
    "cockroach",
    "praying mantis",
    "cicada",
    "leafhopper",
    "lacewing",
    "dragonfly",
    "damselfly",
    "red admiral butterfly",
    "ringlet butterfly",
    "monarch butterfly",
    "small white butterfly",
    "sulphur butterfly",
    "gossamer-winged butterfly",
    "starfish",
    "sea urchin",
    "sea cucumber",
    "cottontail rabbit",
    "hare",
    "Angora rabbit",
    "hamster",
    "porcupine",
    "fox squirrel",
    "marmot",
    "beaver",
    "guinea pig",
    "common sorrel horse",
    "zebra",
    "pig",
    "wild boar",
    "warthog",
    "hippopotamus",
    "ox",
    "water buffalo",
    "bison",
    "ram (adult male sheep)",
    "bighorn sheep",
    "Alpine ibex",
    "hartebeest",
    "impala (antelope)",
    "gazelle",
    "arabian camel",
    "llama",
    "weasel",
    "mink",
    "European polecat",
    "black-footed ferret",
    "otter",
    "skunk",
    "badger",
    "armadillo",
    "three-toed sloth",
    "orangutan",
    "gorilla",
    "chimpanzee",
    "gibbon",
    "siamang",
    "guenon",
    "patas monkey",
    "baboon",
    "macaque",
    "langur",
    "black-and-white colobus",
    "proboscis monkey",
    "marmoset",
    "white-headed capuchin",
    "howler monkey",
    "titi monkey",
    "Geoffroy's spider monkey",
    "common squirrel monkey",
    "ring-tailed lemur",
    "indri",
    "Asian elephant",
    "African bush elephant",
    "red panda",
    "giant panda",
    "snoek fish",
    "eel",
    "silver salmon",
    "rock beauty fish",
    "clownfish",
    "sturgeon",
    "gar fish",
    "lionfish",
    "pufferfish",
    "abacus",
    "abaya",
    "academic gown",
    "accordion",
    "acoustic guitar",
    "aircraft carrier",
    "airliner",
    "airship",
    "altar",
    "ambulance",
    "amphibious vehicle",
    "analog clock",
    "apiary",
    "apron",
    "trash can",
    "assault rifle",
    "backpack",
    "bakery",
    "balance beam",
    "balloon",
    "ballpoint pen",
    "Band-Aid",
    "banjo",
    "baluster / handrail",
    "barbell",
    "barber chair",
    "barbershop",
    "barn",
    "barometer",
    "barrel",
    "wheelbarrow",
    "baseball",
    "basketball",
    "bassinet",
    "bassoon",
    "swimming cap",
    "bath towel",
    "bathtub",
    "station wagon",
    "lighthouse",
    "beaker",
    "military hat (bearskin or shako)",
    "beer bottle",
    "beer glass",
    "bell tower",
    "baby bib",
    "tandem bicycle",
    "bikini",
    "ring binder",
    "binoculars",
    "birdhouse",
    "boathouse",
    "bobsleigh",
    "bolo tie",
    "poke bonnet",
    "bookcase",
    "bookstore",
    "bottle cap",
    "hunting bow",
    "bow tie",
    "brass memorial plaque",
    "bra",
    "breakwater",
    "breastplate",
    "broom",
    "bucket",
    "buckle",
    "bulletproof vest",
    "high-speed train",
    "butcher shop",
    "taxicab",
    "cauldron",
    "candle",
    "cannon",
    "canoe",
    "can opener",
    "cardigan",
    "car mirror",
    "carousel",
    "tool kit",
    "cardboard box / carton",
    "car wheel",
    "automated teller machine",
    "cassette",
    "cassette player",
    "castle",
    "catamaran",
    "CD player",
    "cello",
    "mobile phone",
    "chain",
    "chain-link fence",
    "chain mail",
    "chainsaw",
    "storage chest",
    "chiffonier",
    "bell or wind chime",
    "china cabinet",
    "Christmas stocking",
    "church",
    "movie theater",
    "cleaver",
    "cliff dwelling",
    "cloak",
    "clogs",
    "cocktail shaker",
    "coffee mug",
    "coffeemaker",
    "spiral or coil",
    "combination lock",
    "computer keyboard",
    "candy store",
    "container ship",
    "convertible",
    "corkscrew",
    "cornet",
    "cowboy boot",
    "cowboy hat",
    "cradle",
    "construction crane",
    "crash helmet",
    "crate",
    "infant bed",
    "Crock Pot",
    "croquet ball",
    "crutch",
    "cuirass",
    "dam",
    "desk",
    "desktop computer",
    "rotary dial telephone",
    "diaper",
    "digital clock",
    "digital watch",
    "dining table",
    "dishcloth",
    "dishwasher",
    "disc brake",
    "dock",
    "dog sled",
    "dome",
    "doormat",
    "drilling rig",
    "drum",
    "drumstick",
    "dumbbell",
    "Dutch oven",
    "electric fan",
    "electric guitar",
    "electric locomotive",
    "entertainment center",
    "envelope",
    "espresso machine",
    "face powder",
    "feather boa",
    "filing cabinet",
    "fireboat",
    "fire truck",
    "fire screen",
    "flagpole",
    "flute",
    "folding chair",
    "football helmet",
    "forklift",
    "fountain",
    "fountain pen",
    "four-poster bed",
    "freight car",
    "French horn",
    "frying pan",
    "fur coat",
    "garbage truck",
    "gas mask or respirator",
    "gas pump",
    "goblet",
    "go-kart",
    "golf ball",
    "golf cart",
    "gondola",
    "gong",
    "gown",
    "grand piano",
    "greenhouse",
    "radiator grille",
    "grocery store",
    "guillotine",
    "hair clip",
    "hair spray",
    "half-track",
    "hammer",
    "hamper",
    "hair dryer",
    "hand-held computer",
    "handkerchief",
    "hard disk drive",
    "harmonica",
    "harp",
    "combine harvester",
    "hatchet",
    "holster",
    "home theater",
    "honeycomb",
    "hook",
    "hoop skirt",
    "gymnastic horizontal bar",
    "horse-drawn vehicle",
    "hourglass",
    "iPod",
    "clothes iron",
    "carved pumpkin",
    "jeans",
    "jeep",
    "T-shirt",
    "jigsaw puzzle",
    "rickshaw",
    "joystick",
    "kimono",
    "knee pad",
    "knot",
    "lab coat",
    "ladle",
    "lampshade",
    "laptop computer",
    "lawn mower",
    "lens cap",
    "letter opener",
    "library",
    "lifeboat",
    "lighter",
    "limousine",
    "ocean liner",
    "lipstick",
    "slip-on shoe",
    "lotion",
    "music speaker",
    "loupe magnifying glass",
    "sawmill",
    "magnetic compass",
    "messenger bag",
    "mailbox",
    "tights",
    "one-piece bathing suit",
    "manhole cover",
    "maraca",
    "marimba",
    "mask",
    "matchstick",
    "maypole",
    "maze",
    "measuring cup",
    "medicine cabinet",
    "megalith",
    "microphone",
    "microwave oven",
    "military uniform",
    "milk can",
    "minibus",
    "miniskirt",
    "minivan",
    "missile",
    "mitten",
    "mixing bowl",
    "mobile home",
    "ford model t",
    "modem",
    "monastery",
    "monitor",
    "moped",
    "mortar and pestle",
    "graduation cap",
    "mosque",
    "mosquito net",
    "vespa",
    "mountain bike",
    "tent",
    "computer mouse",
    "mousetrap",
    "moving van",
    "muzzle",
    "metal nail",
    "neck brace",
    "necklace",
    "baby pacifier",
    "notebook computer",
    "obelisk",
    "oboe",
    "ocarina",
    "odometer",
    "oil filter",
    "pipe organ",
    "oscilloscope",
    "overskirt",
    "bullock cart",
    "oxygen mask",
    "product packet / packaging",
    "paddle",
    "paddle wheel",
    "padlock",
    "paintbrush",
    "pajamas",
    "palace",
    "pan flute",
    "paper towel",
    "parachute",
    "parallel bars",
    "park bench",
    "parking meter",
    "railroad car",
    "patio",
    "payphone",
    "pedestal",
    "pencil case",
    "pencil sharpener",
    "perfume",
    "Petri dish",
    "photocopier",
    "plectrum",
    "Pickelhaube",
    "picket fence",
    "pickup truck",
    "pier",
    "piggy bank",
    "pill bottle",
    "pillow",
    "ping-pong ball",
    "pinwheel",
    "pirate ship",
    "drink pitcher",
    "block plane",
    "planetarium",
    "plastic bag",
    "plate rack",
    "farm plow",
    "plunger",
    "Polaroid camera",
    "pole",
    "police van",
    "poncho",
    "pool table",
    "soda bottle",
    "plant pot",
    "potter's wheel",
    "power drill",
    "prayer rug",
    "printer",
    "prison",
    "missile",
    "projector",
    "hockey puck",
    "punching bag",
    "purse",
    "quill",
    "quilt",
    "race car",
    "racket",
    "radiator",
    "radio",
    "radio telescope",
    "rain barrel",
    "recreational vehicle",
    "fishing casting reel",
    "reflex camera",
    "refrigerator",
    "remote control",
    "restaurant",
    "revolver",
    "rifle",
    "rocking chair",
    "rotisserie",
    "eraser",
    "rugby ball",
    "ruler measuring stick",
    "sneaker",
    "safe",
    "safety pin",
    "salt shaker",
    "sandal",
    "sarong",
    "saxophone",
    "scabbard",
    "weighing scale",
    "school bus",
    "schooner",
    "scoreboard",
    "CRT monitor",
    "screw",
    "screwdriver",
    "seat belt",
    "sewing machine",
    "shield",
    "shoe store",
    "shoji screen / room divider",
    "shopping basket",
    "shopping cart",
    "shovel",
    "shower cap",
    "shower curtain",
    "ski",
    "balaclava ski mask",
    "sleeping bag",
    "slide rule",
    "sliding door",
    "slot machine",
    "snorkel",
    "snowmobile",
    "snowplow",
    "soap dispenser",
    "soccer ball",
    "sock",
    "solar thermal collector",
    "sombrero",
    "soup bowl",
    "keyboard space bar",
    "space heater",
    "space shuttle",
    "spatula",
    "motorboat",
    "spider web",
    "spindle",
    "sports car",
    "spotlight",
    "stage",
    "steam locomotive",
    "through arch bridge",
    "steel drum",
    "stethoscope",
    "scarf",
    "stone wall",
    "stopwatch",
    "stove",
    "strainer",
    "tram",
    "stretcher",
    "couch",
    "stupa",
    "submarine",
    "suit",
    "sundial",
    "sunglasses",
    "sunglasses",
    "sunscreen",
    "suspension bridge",
    "mop",
    "sweatshirt",
    "swim trunks / shorts",
    "swing",
    "electrical switch",
    "syringe",
    "table lamp",
    "tank",
    "tape player",
    "teapot",
    "teddy bear",
    "television",
    "tennis ball",
    "thatched roof",
    "front curtain",
    "thimble",
    "threshing machine",
    "throne",
    "tile roof",
    "toaster",
    "tobacco shop",
    "toilet seat",
    "torch",
    "totem pole",
    "tow truck",
    "toy store",
    "tractor",
    "semi-trailer truck",
    "tray",
    "trench coat",
    "tricycle",
    "trimaran",
    "tripod",
    "triumphal arch",
    "trolleybus",
    "trombone",
    "hot tub",
    "turnstile",
    "typewriter keyboard",
    "umbrella",
    "unicycle",
    "upright piano",
    "vacuum cleaner",
    "vase",
    "vaulted or arched ceiling",
    "velvet fabric",
    "vending machine",
    "vestment",
    "viaduct",
    "violin",
    "volleyball",
    "waffle iron",
    "wall clock",
    "wallet",
    "wardrobe",
    "military aircraft",
    "sink",
    "washing machine",
    "water bottle",
    "water jug",
    "water tower",
    "whiskey jug",
    "whistle",
    "hair wig",
    "window screen",
    "window shade",
    "Windsor tie",
    "wine bottle",
    "airplane wing",
    "wok",
    "wooden spoon",
    "wool",
    "split-rail fence",
    "shipwreck",
    "sailboat",
    "yurt",
    "website",
    "comic book",
    "crossword",
    "traffic or street sign",
    "traffic light",
    "dust jacket",
    "menu",
    "plate",
    "guacamole",
    "consomme",
    "hot pot",
    "trifle",
    "ice cream",
    "popsicle",
    "baguette",
    "bagel",
    "pretzel",
    "cheeseburger",
    "hot dog",
    "mashed potatoes",
    "cabbage",
    "broccoli",
    "cauliflower",
    "zucchini",
    "spaghetti squash",
    "acorn squash",
    "butternut squash",
    "cucumber",
    "artichoke",
    "bell pepper",
    "cardoon",
    "mushroom",
    "Granny Smith apple",
    "strawberry",
    "orange",
    "lemon",
    "fig",
    "pineapple",
    "banana",
    "jackfruit",
    "cherimoya (custard apple)",
    "pomegranate",
    "hay",
    "carbonara",
    "chocolate syrup",
    "dough",
    "meatloaf",
    "pizza",
    "pot pie",
    "burrito",
    "red wine",
    "espresso",
    "tea cup",
    "eggnog",
    "mountain",
    "bubble",
    "cliff",
    "coral reef",
    "geyser",
    "lakeshore",
    "promontory",
    "sandbar",
    "beach",
    "valley",
    "volcano",
    "baseball player",
    "bridegroom",
    "scuba diver",
    "rapeseed",
    "daisy",
    "yellow lady's slipper",
    "corn",
    "acorn",
    "rose hip",
    "horse chestnut seed",
    "coral fungus",
    "agaric",
    "gyromitra",
    "stinkhorn mushroom",
    "earth star fungus",
    "hen of the woods mushroom",
    "bolete",
    "corn cob",
    "toilet paper",
]
SOURCE_HASHES = {
    "inference/ml-mobileclip/eval/zeroshot_imagenet.py": "77b02c931eb7a98d3d3b7a53772f228289bbaa3a84dfa3559e652c704fb13093",
    "inference/ml-mobileclip/mobileclip/__init__.py": "1e36a5dd9bb1dd291cba40116ced611fc3598b44a3536e4c9859e3a0e3cc2e39",
    "inference/ml-mobileclip/mobileclip/clip.py": "2bd44c3cc9dad132b8b1977aa94d5517e593d5a6a27eed58c42bb9b0879c96dc",
    "inference/ml-mobileclip/mobileclip/configs/mobileclip_b.json": "f947896526ada336578ab674c712af390f76a867f093792e17e1749961fb5369",
    "inference/ml-mobileclip/mobileclip/configs/mobileclip_s0.json": "b34a4607bb2bac1f096c05fe2f77b205a9c80a5c528690c9bbfcb6a3b7864d94",
    "inference/ml-mobileclip/mobileclip/configs/mobileclip_s1.json": "1291530ef81e8ed26186bdae8f0652369f67decfb3bba41f248f15aea254cf51",
    "inference/ml-mobileclip/mobileclip/configs/mobileclip_s2.json": "ed62da26bb2620104694b04b778d564de481af31fde9fe4ddf33b8f89bc764bd",
    "inference/ml-mobileclip/mobileclip/image_encoder.py": "cfeda11edf7c65a01618b027e3030c0787c2430e8d062d9c7964a4ebdd36e08e",
    "inference/ml-mobileclip/mobileclip/logger.py": "ef203982457e08ec2a69572a14082925481e55406f988c3f8431be51072adb7a",
    "inference/ml-mobileclip/mobileclip/models/__init__.py": "f85ac947afed7d7f950f6fd21e406d84c96e09b035ea237e44e522720f9870e0",
    "inference/ml-mobileclip/mobileclip/models/mci.py": "a1c39c1a6ed8053d160983dad6615565ecc11520bf47bccd3ebfc43e433a2536",
    "inference/ml-mobileclip/mobileclip/models/vit.py": "b47979dd492af97a37fdcde4c2def7ba2280ae02d3e73861e1fdfeba9092bc48",
    "inference/ml-mobileclip/mobileclip/modules/__init__.py": "c4805da2d1d44882d44f0f549b835f2ee9c312d36e415291719955870262877f",
    "inference/ml-mobileclip/mobileclip/modules/common/__init__.py": "c4805da2d1d44882d44f0f549b835f2ee9c312d36e415291719955870262877f",
    "inference/ml-mobileclip/mobileclip/modules/common/mobileone.py": "450517f3b7b3ffacb11c1a03a28f601bdb7e2be2b963ae4ebb2dda59fbcbb107",
    "inference/ml-mobileclip/mobileclip/modules/common/transformer.py": "d387c39fc7b4a73a8a78d94007fa455ab383c07e7e226708b85c44990b0e8e4a",
    "inference/ml-mobileclip/mobileclip/modules/image/__init__.py": "c4805da2d1d44882d44f0f549b835f2ee9c312d36e415291719955870262877f",
    "inference/ml-mobileclip/mobileclip/modules/image/image_projection.py": "978d1821606e9d1fc9627f91c541f46f9ce45753a706d6b318f87b1dca264260",
    "inference/ml-mobileclip/mobileclip/modules/image/replknet.py": "91b7194d3dca01da6fec8a5f453ecc08b12b8def229b6e813a5f00e17fb873b9",
    "inference/ml-mobileclip/mobileclip/modules/text/__init__.py": "c4805da2d1d44882d44f0f549b835f2ee9c312d36e415291719955870262877f",
    "inference/ml-mobileclip/mobileclip/modules/text/repmixer.py": "a32584d33bfc193cdfd3fe407f83feaeea8694aaa1d25ede13d2a98f072faf67",
    "inference/ml-mobileclip/mobileclip/modules/text/tokenizer.py": "839ebd28e34f177dc9fb6056820854cb75dc8f4bc313e834d16d58a4e6621b09",
    "inference/ml-mobileclip/mobileclip/text_encoder.py": "6b5a6576b5217991c85f03b7f743fc8ff1c90e87ec4ca1b64aecb957ac5c1d6d",
    "inference/vendor/ftfy/__init__.py": "7a45fa65b2674775319a05b0a4cdbfd04a22ce7f36ba4098411bf9ec1b22cb3c",
    "inference/vendor/ftfy/bad_codecs/__init__.py": "b0f29669ef7be2f8dcdc978eb06859f1914d5283d3212c7df3ccc16f127b4884",
    "inference/vendor/ftfy/bad_codecs/sloppy.py": "6f3828640408af3454c5bfaa2660d55fafc4876975e3722ab2d7451456b24c82",
    "inference/vendor/ftfy/bad_codecs/utf8_variants.py": "5a5c8c6ceb5415fb5e3c48ff4a9c434d78ab3c08fc1dcbb1559d5a498029561d",
    "inference/vendor/ftfy/badness.py": "8ce47eb9c01f5fa2d38e650fe047474bde5537beba5971b722ca6b4079df6fd3",
    "inference/vendor/ftfy/chardata.py": "b405eaad7d98df306c9406688fab45072f989feffe530175baccef28dedc55c9",
    "inference/vendor/ftfy/cli.py": "abd0cd8b82ee84a1ab95ea07fd9dda07a274a124f7e1ad9659ab5aa7b39dafbb",
    "inference/vendor/ftfy/fixes.py": "1bc5d02b332572cc3868f851ad081cc0031cc6a6ad7fb10398d68eaec63e0ba5",
    "inference/vendor/ftfy/formatting.py": "a5b981ba76327603ecddbc4c8425c5b5a4ccd3fdea4ffca9e9eb19be3bce2999",
    "inference/vendor/open_clip/__init__.py": "f77b4681172075f93bb28c28ab0167b0cf1096cd29a4eefcaa00b79d41270805",
    "inference/vendor/open_clip/bpe_simple_vocab_16e6.txt.gz": "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
    "inference/vendor/open_clip/coca_model.py": "5d380fd83ab8df1995e2b29fbd26f2e8b48f054197628738bc436133ebdb702d",
    "inference/vendor/open_clip/constants.py": "86526f409147ef559a65a49bbc6a82e8b4340a7fb476b039eef7ca0301a9736d",
    "inference/vendor/open_clip/convert.py": "796c26cdcab8055edecdcee5e0afddde07cf8b6f2e50521b1b31f2434f649c9b",
    "inference/vendor/open_clip/factory.py": "e161e0e470a77bdec8c4da46e2ebbf5a1a83f952f0314c7340272f6792e1a867",
    "inference/vendor/open_clip/hf_configs.py": "1f29974215001c88b68c9ed77fa91eab3129347c8245a5c0516c803c630dd807",
    "inference/vendor/open_clip/hf_model.py": "a02c7eded58ab452d8cdfbc8dcd0e2033d8f4fa2427fba49d02f39aa9f83a1a7",
    "inference/vendor/open_clip/loss.py": "f34d79c1edc257fc2c459d22d403de27003c9e2e05b4f671c39c1e2b15098f7a",
    "inference/vendor/open_clip/model.py": "af1ea24220ddb928fcafcca302b57dd4e2222f865feab7168b1b954f3bfc3d30",
    "inference/vendor/open_clip/model_configs/EVA01-g-14-plus.json": "818a6bbd661e27a6b3ff0d4c26e5394516cf407b06fd5c45b053fd360ba8fd80",
    "inference/vendor/open_clip/model_configs/EVA01-g-14.json": "158832e2457b0a520b04eb3f6f2206cc3ade922ebcfe7460b57cc49b509c458a",
    "inference/vendor/open_clip/model_configs/EVA02-B-16.json": "710c46f5ffe3e850d15e070ff7b60f51977bd5b1787d2aae81c72a5243cb91fb",
    "inference/vendor/open_clip/model_configs/EVA02-E-14-plus.json": "6e5ed3af4cc263db6535c8eebf5fd1bbf70df706c0f056e23ce363ee0b2ec630",
    "inference/vendor/open_clip/model_configs/EVA02-E-14.json": "6490bdc1a9786c2cd384fb4f96425ed343875c2f4791a8edb7a59a0cee060b1f",
    "inference/vendor/open_clip/model_configs/EVA02-L-14-336.json": "fd39103806d6316a620e70b153d19afdfe6d1c925d60c546e8f5fffeb022961f",
    "inference/vendor/open_clip/model_configs/EVA02-L-14.json": "273c4fec39646cb0f25f5f85cd133b00ddcae817dfc692b799156217fd93d2be",
    "inference/vendor/open_clip/model_configs/MobileCLIP-B.json": "00e8e240741464c9776c3179b257f0c260bcd1ca7abf2aa788fae5db0a9e3d8c",
    "inference/vendor/open_clip/model_configs/MobileCLIP-S1.json": "0f269da3693e8555cfbd308570766540ebcce70f31143b27549eae7ef25316d2",
    "inference/vendor/open_clip/model_configs/MobileCLIP-S2.json": "4bd3130ec0b2669de4c5c01165f2933e1da4b84de7bc33f7011d2ae63a2582af",
    "inference/vendor/open_clip/model_configs/MobileCLIP2-B.json": "00e8e240741464c9776c3179b257f0c260bcd1ca7abf2aa788fae5db0a9e3d8c",
    "inference/vendor/open_clip/model_configs/MobileCLIP2-L-14.json": "47c5dcf11f5b12ec33dbf456fcd8976395facbb7f090b4f2177aef670f13af3e",
    "inference/vendor/open_clip/model_configs/MobileCLIP2-S0.json": "74554e7c5685b8876a4394e67bc442041939945ecb0cc9133956a2a4ac3db8eb",
    "inference/vendor/open_clip/model_configs/MobileCLIP2-S2.json": "4bd3130ec0b2669de4c5c01165f2933e1da4b84de7bc33f7011d2ae63a2582af",
    "inference/vendor/open_clip/model_configs/MobileCLIP2-S3.json": "b1d4ea4cd38f37cc4dd418a6aceb3b94e65fec6267006a54f56ccbaddaceef35",
    "inference/vendor/open_clip/model_configs/MobileCLIP2-S4.json": "a91ea534a9420fe788ec834fca502988a6783df1cc0b5aeeb4ee4c575fb108c7",
    "inference/vendor/open_clip/model_configs/PE-Core-B-16.json": "2f11d4c1a43752fd88a1cbe63985d562b83d30eb7b89c8e4ee13d37e23e21459",
    "inference/vendor/open_clip/model_configs/PE-Core-L-14-336.json": "d98c06090e64eddd7f721d31d3ddc46927be2bb29cfc0bfcc863094d01b218ee",
    "inference/vendor/open_clip/model_configs/PE-Core-S-16-384.json": "99be95bc722bf6b05a5c3b7e53d1a787ede1d8def35c212fa5116c239b2c2e19",
    "inference/vendor/open_clip/model_configs/PE-Core-T-16-384.json": "ba60d2e83a1a065ceec2b2b13d6055145627d48e0c59518397c1a59761deeda4",
    "inference/vendor/open_clip/model_configs/PE-Core-bigG-14-448.json": "482ff16614634f9ff56f4b0a769f5025c04194d19d24a9bdb2144db5122d38b3",
    "inference/vendor/open_clip/model_configs/RN101-quickgelu.json": "24dd435eec6871d7675bd6b02098e71e105a957aa6a3a59153b03181103756b5",
    "inference/vendor/open_clip/model_configs/RN101.json": "0466aae72c1cd259a8655e25af3170d54acb4cbac95304cb9832d68e0716538b",
    "inference/vendor/open_clip/model_configs/RN50-quickgelu.json": "079e9c4f3d7808a767de08061ab417f98d9e8aaaecec6510949cad0c0c389a41",
    "inference/vendor/open_clip/model_configs/RN50.json": "a5b9845a44b5a052fb1697055b41b492171aa84868f1408e5fed7e6077d046d4",
    "inference/vendor/open_clip/model_configs/RN50x16-quickgelu.json": "c978b6861248f38a0aa58a6a0fd938a276f25acd6b0ceb808eb15966823fd30a",
    "inference/vendor/open_clip/model_configs/RN50x16.json": "971064787fdc0266bb51d924db6f7f5311763118733315b54f2a9e52bdb64d50",
    "inference/vendor/open_clip/model_configs/RN50x4-quickgelu.json": "933c01cc92e2ecee71c5e95c4aaf16ebe9bdac354bf2aee4cd450a31fa817884",
    "inference/vendor/open_clip/model_configs/RN50x4.json": "aea39b4ec952ccfe1b7f9242a9c0d36e1abeb90f5c6fd4b2cfac6e402462df72",
    "inference/vendor/open_clip/model_configs/RN50x64-quickgelu.json": "8f113bff3abe62326bb922e58b84eb78911be6aa33973a8b13f10659206c2e0f",
    "inference/vendor/open_clip/model_configs/RN50x64.json": "c9547262af1b739ca64766246b12d9b5e51f33c354f2bb1d8fe871dbb2ded3de",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP-256.json": "5b5bc1d47748d1681c3b843bc6d5fc77f36ac2ddb07db7a2a2c0c07ec19d5c0b",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP-384.json": "5011115711c21dae3a6efc4983461bac7ebae227c0155ed345802754b6616bbe",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP-512.json": "4cf5c83e3fcee1c55174cdf85bc637c6d05d0d80da8c954658f1373c84b9c37a",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP-i18n-256.json": "333feb29b23ee26be33221a6b5e085b19d8e7d8270375940abc076461c0a58bd",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP.json": "0c49495bdaeb419c02bf0de9c948b69b52547fb781d17a08ca32e95c1b63f40b",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP2-256.json": "32a5eae7feee02d2c0b64ac07eb3aa0c6b9c47f523b957cdb87ff10dd2b03678",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP2-384.json": "923de688a48391b6175894c511b9b08531e381f2d98c2e189058a23452832c60",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP2-512.json": "0af8fc3538a80008861161db0009b74d547312e7f94dede1082f2c0aa1d90e30",
    "inference/vendor/open_clip/model_configs/ViT-B-16-SigLIP2.json": "9e67b3fe44dee77db7507034e39a63afbaa06a25c6bc8fda81912f43462a3192",
    "inference/vendor/open_clip/model_configs/ViT-B-16-plus-240.json": "09b2a65ea7bf757440b89b52e7a09ff85d556635f0e3a4ca76109e42aac6e351",
    "inference/vendor/open_clip/model_configs/ViT-B-16-plus.json": "8e0c645c9190b34c48c281cbc243e1ed7c3fd3c1ee5f2c5885fe9c17b11c327a",
    "inference/vendor/open_clip/model_configs/ViT-B-16-quickgelu.json": "4be2e81cacf5acb157cd56af7ddf7ae04ecf64b4a50953ddb690b33dc929614d",
    "inference/vendor/open_clip/model_configs/ViT-B-16.json": "66d48767ab11591f4af2d2d1bf21845c3f2bea17ac70e0989991ff166a53ae52",
    "inference/vendor/open_clip/model_configs/ViT-B-32-256.json": "16a91bb7023b8c720f8d2cab8b8245cb4d91d4d149b6c4b732a4c0b0bd3e0e52",
    "inference/vendor/open_clip/model_configs/ViT-B-32-SigLIP2-256.json": "567b711113dad51c5c25f4e39a3730e99a7e27eac18f9c4f6f16b8bbc074ae19",
    "inference/vendor/open_clip/model_configs/ViT-B-32-plus-256.json": "fcb771914c59371ec222f05dd5af44a5da74c72855c1c686f3f9701c95d64732",
    "inference/vendor/open_clip/model_configs/ViT-B-32-quickgelu.json": "437dc6acc8455267c2646e84f880a026d91ac20828db9b100b18a5edba0e767a",
    "inference/vendor/open_clip/model_configs/ViT-B-32.json": "743f4fcee3aea1705c1865f89a3767d816513769f57eb483a9eea3e610ebe633",
    "inference/vendor/open_clip/model_configs/ViT-H-14-378-quickgelu.json": "8f286de8d3884d340ff7d728f9defa36e6f5573d1c0a036da6da5a38150d484b",
    "inference/vendor/open_clip/model_configs/ViT-H-14-378.json": "60bfc2adb120b4bb2b5ab497089e848f7a3a686d75f4654b9780ed53833be922",
    "inference/vendor/open_clip/model_configs/ViT-H-14-CLIPA-336.json": "116c13bd106cf3d2bf555fe7ca86413e6f6a428bea5adb31d3af81a3d00d2974",
    "inference/vendor/open_clip/model_configs/ViT-H-14-CLIPA.json": "d1a3c42091754ceae93a8b11de41ee0f8ee75f20b028c69b385c6a694768e17a",
    "inference/vendor/open_clip/model_configs/ViT-H-14-quickgelu.json": "b848bf57a19fe06d54d360b27396ba169e014936ee385e6bcb243764146efa8b",
    "inference/vendor/open_clip/model_configs/ViT-H-14-worldwide-378.json": "8a2b9e635f0da0f01323b79f2ad21107d26acdccb5e7b26c17e9ed6c4ecdeece",
    "inference/vendor/open_clip/model_configs/ViT-H-14-worldwide-quickgelu.json": "2e54b5df0dee176f80b37754bcdfd4ba5e2e1bd75b18a2987a8cf9aa42d3d11e",
    "inference/vendor/open_clip/model_configs/ViT-H-14-worldwide.json": "e1360647d8c85046b5ba9195d5a61f722a5623a2bfa98a012c9bc348c8a627f8",
    "inference/vendor/open_clip/model_configs/ViT-H-14.json": "8b5bd11e1775f0fd79227ba05c07f3339b1c4da2e0f21f5426631774a84a6058",
    "inference/vendor/open_clip/model_configs/ViT-H-16.json": "45c950e8c98300b5e0085781e9f91cc6f12ff94b43d0ed0f9687ed993209e8ef",
    "inference/vendor/open_clip/model_configs/ViT-L-14-280.json": "848f42db24beda55ce044fb82cc4ffae34fa3a769184c2187a71e5074df209c1",
    "inference/vendor/open_clip/model_configs/ViT-L-14-336-quickgelu.json": "1b0b825cd3f8711fd5e5d70bcdf899d77a81773a6ea9d10f511be46d591b2b38",
    "inference/vendor/open_clip/model_configs/ViT-L-14-336.json": "980d8da26bf11b651426addb113881f24f707589ebecc7b882269e3678b33e84",
    "inference/vendor/open_clip/model_configs/ViT-L-14-CLIPA-336.json": "c2757b77120d5e6e1954edb2753662f91624acc39728ef936a469620d63bc0f8",
    "inference/vendor/open_clip/model_configs/ViT-L-14-CLIPA.json": "f2736ed6148cee6862d3248c36e0fc181f3f9e6ef6b1d3f8959e944a53f1298a",
    "inference/vendor/open_clip/model_configs/ViT-L-14-quickgelu.json": "05618c9aeb50d41100bc778209d59cdea49687684e5009aec4ccf1b85a7ee272",
    "inference/vendor/open_clip/model_configs/ViT-L-14-worldwide-quickgelu.json": "bbbe6f148969ab4e401e48ce1433d6a92f041e4b01075ebd5e9103bd0ff591ef",
    "inference/vendor/open_clip/model_configs/ViT-L-14-worldwide.json": "9c30cfbb7ab1289368668eea89820f1fb82a0cda030b5273fa839056cdbb1c32",
    "inference/vendor/open_clip/model_configs/ViT-L-14.json": "616750a927ea8d8b0b8e4ec93179cab3df9e4f1531cb60cc5dd6882cb063888b",
    "inference/vendor/open_clip/model_configs/ViT-L-16-320.json": "e4b766875aa5b1b303db804bb446d4c78213ed34bc089e79297b14287b952331",
    "inference/vendor/open_clip/model_configs/ViT-L-16-SigLIP-256.json": "dfec7d35911d6fc6765acb584d841fb90291912ad12b22017a7e3938a8ad11e1",
    "inference/vendor/open_clip/model_configs/ViT-L-16-SigLIP-384.json": "7f8dbbf9bab9aad2b8699045dbacb81293fb113d1e7ad58fc47b0612df60d32e",
    "inference/vendor/open_clip/model_configs/ViT-L-16-SigLIP2-256.json": "04d9c3de8ae9be3b6a4b37abe2258202cdbdac42a154c43668c78db610206895",
    "inference/vendor/open_clip/model_configs/ViT-L-16-SigLIP2-384.json": "70fd2339f5738465c50abc4755215a1ed67e49517db3d8fb47d31d9ab939b0df",
    "inference/vendor/open_clip/model_configs/ViT-L-16-SigLIP2-512.json": "21e1c2432ba2d9d716975ea943217cd34cd3e6ad2ee00928e6018eef439a8cd9",
    "inference/vendor/open_clip/model_configs/ViT-L-16.json": "eae893277137e6cd4f071265423d135663528018cc13bdbf50709feaa80284fa",
    "inference/vendor/open_clip/model_configs/ViT-M-16-alt.json": "a7888dab87466d26cdd7fe6b1df995c17028ca21b8e6848aa9ff549cd57fdf08",
    "inference/vendor/open_clip/model_configs/ViT-M-16.json": "22852ee6d1e4c977f99b79d837fe226c315f75c16a22f809a16df6a2c1792d49",
    "inference/vendor/open_clip/model_configs/ViT-M-32-alt.json": "a1be2c52a813f752842683c60472712bbe6cf10a8adbeecff94cfe0c9f5ef310",
    "inference/vendor/open_clip/model_configs/ViT-M-32.json": "30b866c3c488a841903f0ce0892224cf6cd88924186a2f1bf5cca90fe3e529ef",
    "inference/vendor/open_clip/model_configs/ViT-S-16-alt.json": "377ff96ac3126125c2d59f71567542ab4563230b1cf94287614dd12df86e78ff",
    "inference/vendor/open_clip/model_configs/ViT-S-16.json": "68a3b267da2d98daa52d6df7f9e7764dfe68b619e2ddcda0ab7a0074d5057beb",
    "inference/vendor/open_clip/model_configs/ViT-S-32-alt.json": "8e60da19a82ea42e7c97102ae551d31497da66dbb11793800875584fcb46c760",
    "inference/vendor/open_clip/model_configs/ViT-S-32.json": "f8eeef14759a63a27686abd7eba45ae45b69f0344c32fbff67c059c8f016da3b",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-14-SigLIP-378.json": "6c918e607c17761c18d7fdd254dcdf6d643a4575f1cc4d75338b0d794ce31c81",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-14-SigLIP-384.json": "a0cc409efb645c37d8763ae08796f2a5b617f27df357c7f3cb22d22dd6ca0af4",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-14-SigLIP.json": "f38301e1b87d3ea2ebed8df9d529cc7c6776001f539c8193b0b7ad229ab269ec",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-14-SigLIP2-378.json": "0d929f49e7c505b90c5c0b860f8b1b36edea6a2e2a9da9fb5b59333b9ea6a3d8",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-14-SigLIP2.json": "a3b90df8846cf31d2bea2aa9744387265bba191b9d18eef9c46cb5c11616fe3f",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-16-SigLIP-i18n-256.json": "e36debed84f468ec885d81f720d35189c8f584c283976183bdcfc8c4aa7dcfc0",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-16-SigLIP2-256.json": "834f0ab65d6476c81ddad91d0aa2e1e53ee424ff5f457d508ab68d513767f322",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-16-SigLIP2-384.json": "d0cfc3e3298bf58208fe1e21a9f971cfe3eb6d03156540a649878f1e73f1df1d",
    "inference/vendor/open_clip/model_configs/ViT-SO400M-16-SigLIP2-512.json": "3d35db6a1e2884f5d10cc1ade2da5c2f1ef964dc3b289203bab5969f4091c94b",
    "inference/vendor/open_clip/model_configs/ViT-bigG-14-CLIPA-336.json": "92391b33e657cc1349b8a0a4db2da0e5906cad17caf9390ab22014d6df62169f",
    "inference/vendor/open_clip/model_configs/ViT-bigG-14-CLIPA.json": "dfdd52a989e3f7d71899c6d12b6df175437b5d5d48e53e6a0e4a0ac5b2eb282c",
    "inference/vendor/open_clip/model_configs/ViT-bigG-14-quickgelu.json": "63ea67c863fdc6556a6ea5305d2952c4be270dce4f46ad2e6fee5ebc913d4b20",
    "inference/vendor/open_clip/model_configs/ViT-bigG-14-worldwide-378.json": "04491490d5a6c12bbd8a94931cb78b29ba36db3ef212f268ed88cdc85265e8f5",
    "inference/vendor/open_clip/model_configs/ViT-bigG-14-worldwide.json": "d27154c274649fa718eddab448469c3550025e6d604fe40e3d0231d6fdf41d7e",
    "inference/vendor/open_clip/model_configs/ViT-bigG-14.json": "6f5fc4e85739ca3546804e30178f5241b3be2becd8cf52c282b6e90c742a9f30",
    "inference/vendor/open_clip/model_configs/ViT-e-14.json": "27e8d32a1c7727ef84fb4ab2c337b69fcb7aae96243c8bcfb4b4bbaffd2a83d1",
    "inference/vendor/open_clip/model_configs/ViT-g-14.json": "463160a932f75774ded241d4217eebd172fe7c03c24646530a24b89b20148df5",
    "inference/vendor/open_clip/model_configs/ViT-gopt-16-SigLIP2-256.json": "9ad68373eda0b194b30fa25aea8f8ca684c61452f6f0f2f04dea188c52bea2fd",
    "inference/vendor/open_clip/model_configs/ViT-gopt-16-SigLIP2-384.json": "72affc363f19c071cbfdf8e1f1beda747c4358f99c35d323eefa4f2ca8dfc148",
    "inference/vendor/open_clip/model_configs/ViTamin-B-LTT.json": "c3cb4bd42178dc2e1287bef196d2df51c15c903c7952e12ba845738a782b14d6",
    "inference/vendor/open_clip/model_configs/ViTamin-B.json": "cbeac0b6752d40cf30bc3b921f6935c32a5364230266a58640d12fe456d034e5",
    "inference/vendor/open_clip/model_configs/ViTamin-L-256.json": "187e58c8a83152afd07ed152a89ff72359b370cfa3d3c37047a50fdf07bfb70c",
    "inference/vendor/open_clip/model_configs/ViTamin-L-336.json": "7540cf0ae4610c437ae54eeed67c6f5ed9df266d76810bdb99c72019f1eeb1fd",
    "inference/vendor/open_clip/model_configs/ViTamin-L-384.json": "946d7c5304f9d07819595436a89ce0042b3c077ced7c3a01f844ff33a8263d14",
    "inference/vendor/open_clip/model_configs/ViTamin-L.json": "0d8b1e104c41b7d1ef88e3d6fcd959ab008c20fd5fd2f1fbabf3218dc61eef8d",
    "inference/vendor/open_clip/model_configs/ViTamin-L2-256.json": "ceb9934619b4dfba8e02d8f7fa23c01fc61e18a66f7447bf3c0e51ec32e06748",
    "inference/vendor/open_clip/model_configs/ViTamin-L2-336.json": "fc07cb24ffeeca27d9647530de8901c43866d83032f99d75befa0fd70126bd7d",
    "inference/vendor/open_clip/model_configs/ViTamin-L2-384.json": "d117c016cc118c9471aac39d0503b22f106bc6f78999b13a8608b8fe23211afd",
    "inference/vendor/open_clip/model_configs/ViTamin-L2.json": "201fbb32d3c48561a135ff4e88d5871c402bcaab3ee701b44694c0499eeae10a",
    "inference/vendor/open_clip/model_configs/ViTamin-S-LTT.json": "95d5b97d0b49c35740eba804868786e42a2bd3796a330c40bf3b9202dc45ab1b",
    "inference/vendor/open_clip/model_configs/ViTamin-S.json": "89f01571536b6e440ec2effbf2ba59af7a6a6352554a46d1caf5266b1a1bc54d",
    "inference/vendor/open_clip/model_configs/ViTamin-XL-256.json": "4d54175e057acc88053de64375372628fd8759df93279bcf15917ee1808fdf2e",
    "inference/vendor/open_clip/model_configs/ViTamin-XL-336.json": "b28babed5ad359f3c38aca3e2d1fc6475a72471cbe77f1af4bc02a7298adea16",
    "inference/vendor/open_clip/model_configs/ViTamin-XL-384.json": "f8a6f0f2733b595958ed38049c686d60b7699edec4609965b98d9daba5de7881",
    "inference/vendor/open_clip/model_configs/coca_ViT-B-32.json": "5dc0a9a7803fefb45fadd78ae534839d2adc258efe4b732fdf9c370b49caeee5",
    "inference/vendor/open_clip/model_configs/coca_ViT-L-14.json": "709768239a6598fe13f19f1ccffd152d503c4c51847ea211f4aefec2158a91f8",
    "inference/vendor/open_clip/model_configs/coca_base.json": "41ea88529c52700715eba5e90ac0e4edca4453346195d1c305cb71ab7d8c75e0",
    "inference/vendor/open_clip/model_configs/coca_roberta-ViT-B-32.json": "f1a2bf83f300285c7428b3aa8f5dcffa35bffb6b28291054e131097adcdddfa6",
    "inference/vendor/open_clip/model_configs/convnext_base.json": "aca749568baacbeed4d9e80259440f377023b42744ac26ab2f3a01a0eeea9b84",
    "inference/vendor/open_clip/model_configs/convnext_base_w.json": "3de1efb055e506c05952ef13faef6eedabcd68a001d0f7df2c595541f3c3f66a",
    "inference/vendor/open_clip/model_configs/convnext_base_w_320.json": "37b39ef036e6c949af1d5a2f404e469cc216e2ee73d290d0e3169e326f367e93",
    "inference/vendor/open_clip/model_configs/convnext_large.json": "571e78940760a9f389169da9eda00f32f584bb9814bc507fb79e5051c771c29b",
    "inference/vendor/open_clip/model_configs/convnext_large_d.json": "76a8d687335fb75dc02c10bac5de66f7f687e3ab8b23cf0f372ebf86fb0ce58a",
    "inference/vendor/open_clip/model_configs/convnext_large_d_320.json": "44c8dea391af808d38e16d4ff489e2f498bbfa35a974deb9f7273d8932c56679",
    "inference/vendor/open_clip/model_configs/convnext_small.json": "54c0d8b6168b6a7907e32ff8134ef096aa1b1e2100c815f366b728b7fcedd122",
    "inference/vendor/open_clip/model_configs/convnext_tiny.json": "c919729a818c48f95371c8b52030c96513cf2d38e28a94a098be78da3b345e89",
    "inference/vendor/open_clip/model_configs/convnext_xlarge.json": "320f6ee194db97b3b98511ccd9086f29d65ca69bfe1889686f0b4d3fda4334f2",
    "inference/vendor/open_clip/model_configs/convnext_xxlarge.json": "5017c8577bfe979ebcf227b0d651b783809717a12177905d7ce71254b363108e",
    "inference/vendor/open_clip/model_configs/convnext_xxlarge_320.json": "ab4f469f9ef8df163259e91f145f0a7b2fec21824fb1c2dfa863cc6ab01b52f4",
    "inference/vendor/open_clip/model_configs/mt5-base-ViT-B-32.json": "4500e4afbf60fb7de67eeb29b17ad0d16543e83169bc6d26d1e146cb7db36e56",
    "inference/vendor/open_clip/model_configs/mt5-xl-ViT-H-14.json": "ef39c8cd72497262ee30284ec7a76b7fdfba47451aad414e9202cffc40a3d700",
    "inference/vendor/open_clip/model_configs/nllb-clip-base-siglip.json": "431a98c2b575b62248c792f84f94503d42f66cf740a3109382f21addf4e530ff",
    "inference/vendor/open_clip/model_configs/nllb-clip-base.json": "bd0513883ac288fadb048ec501a3bb2dab21fa304ac39a32f670f4c93268bf21",
    "inference/vendor/open_clip/model_configs/nllb-clip-large-siglip.json": "d2102a3683662468f0394779114e155526835d7a1cc269ca8b2922fb3d306e97",
    "inference/vendor/open_clip/model_configs/nllb-clip-large.json": "62e73e592f50963b22f7288c14a39c115a9210af2dacc985a18aa75b7b1a65e5",
    "inference/vendor/open_clip/model_configs/roberta-ViT-B-32.json": "e3d92d60e6522a09c0282c44499d4c26b6cd51448538073d4401920f30985f81",
    "inference/vendor/open_clip/model_configs/swin_base_patch4_window7_224.json": "1cb823b9fab9bd851d81ac0af751ccb7fa9ed1ebb31a16cea29e01ca8c3edd87",
    "inference/vendor/open_clip/model_configs/vit_medium_patch16_gap_256.json": "50426397fc6e28e205df55b9aadedc49c47e73904229ea588fcef29e0e65a07f",
    "inference/vendor/open_clip/model_configs/vit_relpos_medium_patch16_cls_224.json": "b0539ae19daff98d4edfabfd711a808e01bc362e23414438dd158ec430dd7b28",
    "inference/vendor/open_clip/model_configs/xlm-roberta-base-ViT-B-32.json": "16551a11d9af85a667d80b3e6030f0998a1443b08990d81d6e639954e1dace8e",
    "inference/vendor/open_clip/model_configs/xlm-roberta-large-ViT-H-14.json": "313a3be236f830ff4836854379e1ba11f8c263e24bc16b429c4615415de929f8",
    "inference/vendor/open_clip/modified_resnet.py": "4ec3479965ba7e0a316eddf723bf5829896460114d3abf8f9ed5ec9279467ca7",
    "inference/vendor/open_clip/openai.py": "a85761641ab845dd7f676b441140e9fe846be38f30e4bb56b48354b25840c260",
    "inference/vendor/open_clip/pos_embed.py": "153ba2e3de1e50ca1d3b5ffe20309ac8ec085a682c9d1b3f802844b2cc418cbf",
    "inference/vendor/open_clip/pretrained.py": "5ffc377bb61392ca07581b7fa3705ed358d99188082f9a260854b2044ec3bc45",
    "inference/vendor/open_clip/push_to_hf_hub.py": "7cbcc4c599951b1772d53b33db8a91929ab573f1a5b96a777a470889e2c42adc",
    "inference/vendor/open_clip/timm_model.py": "3a9a1d037ffc1cccde8be020b481ce1527533148ead9f02054ca7d5faeb0442a",
    "inference/vendor/open_clip/tokenizer.py": "0ad6b26e5099ef343ba96a75d00e840ece2e8658f321dd81b1a65488405b8807",
    "inference/vendor/open_clip/transform.py": "11c80cb26058a9e6b6af0169d9655ba3a6a704420082f4d789fd3371b4a75eb8",
    "inference/vendor/open_clip/transformer.py": "4e860ad042e0a7d6afeeba2fc9e5f160f7847de38b262360aa9bedf92f69595f",
    "inference/vendor/open_clip/utils.py": "c9a87ff715a2e6527fe37c9243aa2d401b3e5aaf394ff0e97b8f327ce425401e",
    "inference/vendor/open_clip/version.py": "90e660a2429c97324e6f864b4da373e267431a46503338824cd35cf5bf469884",
    "inference/vendor/open_clip/zero_shot_classifier.py": "683bc78fa3c43d6dae522490a331da005fee8664793db654c9fbb6e0c296aea9",
    "inference/vendor/open_clip/zero_shot_metadata.py": "3bd8adb168bdf80fd681a71258e67f2c4d0f8ed73eae9b504ed5063e1726bbe9",
    "inference/vendor/open_clip_train/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "inference/vendor/open_clip_train/data.py": "d272760fe1fc4090b9a8972fe2e703c279b3be017b0b6d5bb2a5693ac3c9778b",
    "inference/vendor/open_clip_train/distributed.py": "ba75ef7895bbdecb355b8af10e246038180f98a923d237123abdbb003cb7a79f",
    "inference/vendor/open_clip_train/file_utils.py": "37b9e166605feefa8de5b8d2b0032ccae8708b5edfa54d82353dafc78bf1b4aa",
    "inference/vendor/open_clip_train/logger.py": "d90ffad0a42e9d8f1b15af6a0db819e178d6a880f8203c6a51368856cd26f3ee",
    "inference/vendor/open_clip_train/main.py": "9c15afe8d1018fa311a44a28fcad9c3119c438c7f82ff87cc91adfd71f5ceb00",
    "inference/vendor/open_clip_train/params.py": "022bfdb4ffcc17bc13ebc927535daa89a799f51987a8c6f68ccd87b4098e9a55",
    "inference/vendor/open_clip_train/precision.py": "9ebca31d589d1b879dce9e8706fbc48e834df1ad4a8cb1486fc2e623ef41edf8",
    "inference/vendor/open_clip_train/profiler.py": "fbaf1aa04fc33f09fc66313126bb62dbf01eb1a7915ff6ed79617cb4dc0c8cd2",
    "inference/vendor/open_clip_train/scheduler.py": "1d6d7cc9612bc5bd32999bea7ce813630c5f8ce4569b0c14e6eebb77f4a595d3",
    "inference/vendor/open_clip_train/train.py": "d160bf867e99e3dc7b5425f5d98bbe4a1d854d33b20234f84360196d0ef97243",
    "inference/vendor/open_clip_train/zero_shot.py": "4b1cf32af0e5d6321e03c587ba477f2b664c409f81f841b5d6324b828b72d1f8",
    "inference/vendor/wcwidth/__init__.py": "79c671dd456892d66e02f6ad1ba35eb41c9516010d90a97d86d9a4d196ac4e60",
    "inference/vendor/wcwidth/table_vs16.py": "84f6eea05c66c6b19fb8169ea2178c4c01a6801d9ae04b9d87162c62890b7faa",
    "inference/vendor/wcwidth/table_wide.py": "bd41e310eb91c35586c94708c362fd1b2999b18bc2d88ddd73ce7c9a56324d83",
    "inference/vendor/wcwidth/table_zero.py": "e197a284b6431fca1b82bc00e9cb7ebeeda5c5ce2dfc3b1fca207da7d3afc5ba",
    "inference/vendor/wcwidth/unicode_versions.py": "ee74a181e458aef645906a5111dafe3e451e5e7b8cf96c5e3a61988fa40d69a1",
    "inference/vendor/wcwidth/wcwidth.py": "4cbcf21f56a17440c33ce20c72a54ee14d20c8ac12c9977302c4a010fb951466",
    "inference/build_text_classifier.py": "ad67b2ece38417a48c2ee033df6e09aaa43753f23b0d4e86e40f368eb05b8d86",
}
CONFIG_SHA256 = "e428373fcc10328a61dca66ff7fde6cdffae9cbd1594293eb36128def4669273"
MODEL_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = MODEL_ROOT.parents[3] / "dataset" / "imagenet-1k"
SYNSETS_SHA256 = "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15"
EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SHANGHAI = timezone(timedelta(hours=8))
for thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[thread_variable] = "1"


def now():
    return datetime.now(SHANGHAI).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_synsets(path):
    if sha256(path) != SYNSETS_SHA256:
        raise ValueError(
            "Synset mapping hash differs from the pinned ImageNet-1k mapping"
        )
    names = Path(path).read_text(encoding="utf-8").splitlines()
    if len(names) != 1000 or len(set(names)) != 1000:
        raise ValueError("Synset mapping must contain exactly 1000 unique entries")
    return names


def image_path(root, name):
    relative = Path(name)
    if relative.is_absolute():
        raise ValueError(f"Image name must be relative to --data-root: {name}")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Missing image or path outside --data-root: {name}")
    if resolved.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {name}")
    return resolved


def build_samples(root, synsets, manifest=None):
    """Return (relative image path, global zero-based model class ID)."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    by_synset = {name: index for index, name in enumerate(synsets)}
    samples = []
    if manifest is not None:
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            if "file_name" not in fields or not fields.intersection(
                {"wnid", "class_id"}
            ):
                raise ValueError(
                    "Manifest requires file_name and wnid or class_id columns"
                )
            for line, row in enumerate(reader, 2):
                if None in row:
                    raise ValueError(f"Malformed manifest CSV at line {line}")
                name = (row.get("file_name") or "").strip()
                wnid = (row.get("wnid") or "").strip()
                class_id = (row.get("class_id") or "").strip()
                if "wnid" in fields and wnid not in by_synset:
                    raise ValueError(
                        f"Unknown or missing wnid at manifest line {line}: {wnid}"
                    )
                if "class_id" in fields and not re.fullmatch(r"[0-9]+", class_id):
                    raise ValueError(
                        f"Invalid model class_id at manifest line {line}: {class_id}"
                    )
                target = by_synset[wnid] if wnid else int(class_id)
                if not 0 <= target < 1000:
                    raise ValueError(
                        f"Model class_id outside 0..999 at manifest line {line}"
                    )
                if wnid and class_id and target != int(class_id):
                    raise ValueError(
                        f"wnid and class_id disagree at manifest line {line}"
                    )
                image_path(root, name)
                samples.append((name, target))
    else:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            relative = path.relative_to(root)
            if len(relative.parts) < 2 or relative.parts[0] not in by_synset:
                raise ValueError(
                    f"Image needs a known wnid directory or a CSV manifest: {relative}"
                )
            image_path(root, relative)
            samples.append((relative.as_posix(), by_synset[relative.parts[0]]))
    seen = set()
    for name, _ in samples:
        resolved = image_path(root, name)
        if resolved in seen:
            raise ValueError(f"Duplicate image path in dataset: {name}")
        seen.add(resolved)
    if not samples:
        raise ValueError("No labeled images found")
    return samples


def select_samples(samples, expected, limit, seed):
    if len(samples) != expected:
        raise ValueError(
            f"Expected {expected} images, found {len(samples)}; check the dataset/manifest"
        )
    counts = Counter(target for _, target in samples)
    if expected == 50000 and (len(counts) != 1000 or set(counts.values()) != {50}):
        raise ValueError(
            "Full ImageNet-1k validation requires 1000 classes with 50 images each"
        )
    if limit is not None:
        if not 1 <= limit <= len(samples):
            raise ValueError("--limit must be between 1 and the indexed image count")
        indices = sorted(random.Random(seed).sample(range(len(samples)), limit))
        return [samples[index] for index in indices]
    return samples


def top5_predictions(cpu_logits):
    """Rank by descending logits; break exact ties by lower canonical class ID."""
    if cpu_logits.ndim != 2 or cpu_logits.shape[1] < 5:
        raise ValueError("Top-5 requires a batch of logits with at least five classes")
    top_ids = cpu_logits.argsort(dim=-1, descending=True, stable=True)[:, :5]
    top_scores = cpu_logits.gather(1, top_ids)
    return top_ids.tolist(), top_scores.tolist()


def init_worker_threads(worker_id, *, output_dir):
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    record = {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "cpu_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
    }
    if (record["cpu_threads"], record["cpu_interop_threads"]) != (1, 1):
        raise RuntimeError("DataLoader worker thread settings differ from 1/1")
    folder = Path(output_dir) / "worker_threads"
    folder.mkdir(exist_ok=True)
    (folder / f"worker_{worker_id}.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


class ImageDataset:
    def __init__(self, root, samples):
        self.root = root
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        name, _ = self.samples[index]
        try:
            with Image.open(self.root / name) as image:
                rgb = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Unable to decode image: {name}") from exc
        return index, rgb


class ImageCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        import torch

        indices, images = zip(*rows)
        return list(indices), torch.stack([self.processor(image) for image in images])


def musa_device_index(value):
    """Parse a MUSA device given as N or musa:N."""
    index = value.removeprefix("musa:")
    if not index.isascii() or not index.isdecimal():
        raise argparse.ArgumentTypeError("Expected a device index or musa:N")
    return int(index)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", "--dataset", type=Path, default=DATASET_DIR / "val"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DATASET_DIR / "hf_labels.csv",
        help="CSV: file_name plus wnid or canonical 0-based class_id",
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument(
        "--synsets", type=Path, default=DATASET_DIR / "imagenet1k_synsets.txt"
    )
    parser.add_argument("--dataset-name", default="ImageNet-1K validation")
    parser.add_argument("--expected-samples", type=int, default=50000)
    parser.add_argument(
        "--limit",
        "--max-images",
        type=int,
        help="Evaluate a seeded random subset, not full validation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="CPU loader workers; 0 runs in the main process",
    )
    parser.add_argument("--device", type=musa_device_index, default=1)
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Warmup batches, excluded from accuracy and timing",
    )
    parser.add_argument(
        "--progress-every", type=int, default=10, help="Print progress every N batches"
    )
    parser.add_argument(
        "--output-dir",
        "--output-root",
        type=Path,
        help="Must not exist; default: result/run_001",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate paths, labels and model hashes without loading torch",
    )
    parser.add_argument("--runtime", choices=("native",), default="native")
    parser.add_argument("--phase", choices=("full", "smoke"))
    args = parser.parse_args()
    if args.phase == "full" and args.limit is not None:
        parser.error("--phase full cannot be combined with --limit")
    if args.phase == "smoke" and args.limit is None:
        args.limit = 32
    if (
        min(args.expected_samples, args.batch_size, args.progress_every) < 1
        or min(args.workers, args.device, args.warmup) < 0
    ):
        parser.error(
            "Counts and batch size must be positive; workers, device and warmup must be nonnegative"
        )
    if (args.expected_samples, args.batch_size, args.workers, args.warmup) != (
        50000,
        32,
        4,
        0,
    ):
        parser.error(
            "Fixed classification settings require expected-samples=50000, batch-size=32, workers=4, warmup=0; use --limit only for a smoke subset"
        )
    return args


def validate_model_config(config, expected):
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"Model configuration differs: {key}: {config.get(key)} != {value}"
            )


def publish_score_bundle(output, result, samples, labels, publish):
    """Convert completed native predictions using the project's unchanged contract."""
    raw = output / "predictions.csv"
    predictions = []
    with raw.open(encoding="utf-8", newline="") as stream:
        for (sample_id, target), row in zip(
            samples, csv.DictReader(stream), strict=True
        ):
            if row["file_name"] != sample_id or int(row["target_id"]) != target:
                raise ValueError(
                    f"Prediction and selected ImageNet label disagree: {sample_id}"
                )
            ranking = json.loads(row["top5_ids"])
            if len(ranking) != 5:
                raise ValueError(f"Missing native Top-5 ranking: {sample_id}")
            predictions.append(
                dict(
                    sample_id=sample_id,
                    prediction=int(row["predicted_id"]),
                    topk=ranking,
                    scores=json.loads(row["top5_scores"]),
                )
            )
    annotation = {
        "schema": "model-eval/classification-annotations/v1",
        "categories": [{"id": i, "name": labels[i]} for i in sorted(labels)],
        "samples": [{"sample_id": name, "label": target} for name, target in samples],
    }
    dataset = result["dataset"]
    metadata = {
        "model": {
            "model_id": result["model_id"],
            "revision": result["verified_model_revision"],
        },
        "dataset": dict(dataset, id="imagenet-1k", split="validation"),
        "qualification": (
            "ImageNet-1K full validation"
            if dataset["coverage"] == "all_indexed_images"
            else "ImageNet-1K smoke subset"
        ),
        "source": {
            "predictions": {"path": str(raw), "sha256": sha256(raw)},
            "ground_truth": {
                "kind": "independent_imagenet_manifest",
                "path": dataset["manifest"],
                "sha256": dataset["manifest_sha256"],
            },
            "model_file_sha256": result["model_file_sha256"],
            "evaluator_source_sha256": result["script_sha256"],
        },
        "native_execution": [dict(result["execution"], settings=result["settings"])],
        "timing": result["timing"],
        "preprocessing": result["preprocessing"],
        "text_classifier": result["text_classifier"],
        "conversion": {
            "sample_id": "original_relative_image_path",
            "ranking": "native_saved_order",
            "class_mapping": "canonical_imagenet_1k",
            "score_type": "scaled_cosine_similarity",
            "dropped_samples": 0,
        },
    }
    bundle = output / "standardized_classification"
    publish(bundle, annotation, predictions, metadata)
    result["scoring_bundle"] = str(bundle)


def evaluate(args, result, log, output):
    root = args.data_root.resolve()
    model_dir = args.model_dir.resolve()
    image_size = 256
    synsets = load_synsets(args.synsets)
    checksum_file = model_dir / "model_files.sha256"
    lines = checksum_file.read_text(encoding="utf-8").splitlines()
    expected_hashes = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        digest, filename = line.split(maxsplit=1)
        if filename in expected_hashes or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid model checksum manifest")
        expected_hashes[filename] = digest
    if expected_hashes != MODEL_HASHES:
        raise ValueError(
            "Model checksum manifest does not identify the uploaded MobileCLIP S0"
        )
    hashes = {name: sha256(model_dir / name) for name in sorted(MODEL_HASHES)}
    if hashes != expected_hashes:
        raise ValueError("Model file hashes differ from the verified manifest")
    config_path = MODEL_ROOT / "inference/deployment_config.json"
    if sha256(config_path) != CONFIG_SHA256:
        raise ValueError("Deployment configuration changed")
    config = json.loads(config_path.read_text())
    validate_model_config(config, MODEL_CONFIG)
    for name, expected in SOURCE_HASHES.items():
        if sha256(MODEL_ROOT / name) != expected:
            raise ValueError("Uploaded source changed: " + name)
    labels = dict(enumerate(CLASS_NAMES))
    indexed = build_samples(root, synsets, args.manifest)
    samples = select_samples(indexed, args.expected_samples, args.limit, args.seed)
    digest = hashlib.sha256()
    for name, target in indexed:
        digest.update(
            json.dumps(
                [name, target, (root / name).stat().st_size], ensure_ascii=False
            ).encode()
            + b"\n"
        )
    result.update(
        {
            "model_id": MODEL_ID,
            "verified_model_revision": MODEL_REVISION,
            "model_dir": str(model_dir),
            "model_file_sha256": hashes,
            "script_sha256": sha256(__file__),
            "synsets_sha256": sha256(args.synsets),
            "source_sha256": SOURCE_HASHES,
            "deployment_config_sha256": CONFIG_SHA256,
            "dataset": {
                "name": args.dataset_name,
                "root": str(root),
                "layout": "csv_manifest" if args.manifest else "wnid_folders",
                "manifest": str(args.manifest.resolve()) if args.manifest else None,
                "manifest_sha256": sha256(args.manifest) if args.manifest else None,
                "indexed_count": len(indexed),
                "selected_count": len(samples),
                "indexed_class_count": len({target for _, target in indexed}),
                "coverage": "all_indexed_images"
                if len(samples) == len(indexed)
                else "random_subset",
                "subset_seed": args.seed if args.limit is not None else None,
                "index_sha256": digest.hexdigest(),
                "index_hash_scope": "Ordered relative paths, canonical targets and file sizes; not image-content hashes.",
            },
            "preprocessing": {
                "source": "uploaded Apple model default_cfg and timm evaluation transform",
                "input_shape": [3, image_size, image_size],
                "rgb": True,
                "random_augmentation": False,
            },
        }
    )
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "wnid", "class_id"])
        writer.writerows((name, synsets[target], target) for name, target in samples)
    log(
        f"Validated {len(indexed)} labeled images; selected {len(samples)}; mapping and model hashes verified."
    )
    if args.validate_only:
        result["status"] = "validated_only_no_inference"
        return

    sys.path.insert(0, str(MODEL_ROOT / "inference"))
    import numpy as np
    import PIL
    import torch
    import torch_musa
    from classification import publish

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import subprocess

    import timm
    import torch.nn.functional as F
    import torchvision
    from torch.utils.data import DataLoader
    from torchvision.transforms import (
        CenterCrop,
        Compose,
        InterpolationMode,
        Resize,
        ToTensor,
    )

    sys.path[:0] = [
        str(MODEL_ROOT / "inference/vendor"),
        str(MODEL_ROOT / "inference/ml-mobileclip"),
    ]
    from mobileclip.modules.common.mobileone import reparameterize_model
    from timm.data import ImageNetInfo

    if ImageNetInfo("imagenet-1k").label_names() != synsets:
        raise ValueError("ImageNet canonical class order mismatch")

    if not torch.musa.is_available() or args.device >= torch.musa.device_count():
        raise RuntimeError(f"MUSA device {args.device} is unavailable")
    torch.musa.set_device(args.device)
    device = torch.device(f"musa:{args.device}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    processor = Compose(
        [
            Resize(256, interpolation=InterpolationMode.BILINEAR),
            CenterCrop(256),
            ToTensor(),
        ]
    )
    result["preprocessing"].update(
        configuration=MODEL_CONFIG,
        transform=str(processor),
        source="MLU590 reference and official MobileCLIP preprocessing",
        override="Uploaded timm bicubic/crop_pct settings are replaced with the paired MobileCLIP bilinear Resize(256) pipeline, matching MLU590.",
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(MODEL_ROOT / "inference/build_text_classifier.py"),
            "--device",
            str(args.device),
            "--output-dir",
            str(output),
            "--probe-image",
            str(root / samples[0][0]),
        ],
        check=True,
    )
    bank = torch.load(
        output / "imagenet_text_classifier.pt", map_location="cpu", weights_only=True
    )
    if (
        bank["class_names"] != CLASS_NAMES
        or bank["text_features"].shape != (1000, 512)
        or bank["temperature"] != 100.0
    ):
        raise ValueError(
            "Generated text classifier does not match the selected ImageNet class order"
        )
    if not torch.isfinite(bank["text_features"]).all().item():
        raise ValueError("Text classifier has nonfinite features")
    classifier = bank["text_features"].T.contiguous().to(device)
    result["text_classifier"] = json.loads(
        (output / "text_classifier_build.json").read_text()
    )
    model_config = json.loads((model_dir / "config.json").read_text())
    model = timm.create_model(
        model_config["architecture"],
        pretrained=False,
        num_classes=512,
        pretrained_cfg_overlay=model_config["pretrained_cfg"],
    )
    loading = model.load_state_dict(
        torch.load(
            model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True
        ),
        strict=True,
    )
    result["weight_loading"] = dict(
        strict=True,
        missing_keys=loading.missing_keys,
        unexpected_keys=loading.unexpected_keys,
    )
    model = reparameterize_model(model.eval()).to(device=device, dtype=torch.float32)
    result["architecture"] = dict(
        name="fastvit_mci0",
        image_embedding_dim=512,
        zero_shot_classes=1000,
        reparameterized=True,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    if model.num_classes != 512:
        raise ValueError("Expected a 512-dimensional image encoder")
    if model.training or {p.dtype for p in model.parameters()} != {torch.float32}:
        raise RuntimeError("Actual model must use eval mode and FP32 parameters")
    if {parameter.device for parameter in model.parameters()} != {device}:
        raise RuntimeError("Model parameters are not all on the selected MUSA device")
    dataset = ImageDataset(root, samples)
    collator = ImageCollator(processor)
    loader_options = {"multiprocessing_context": "spawn"} if args.workers else {}
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collator,
        drop_last=False,
        pin_memory=False,
        worker_init_fn=functools.partial(init_worker_threads, output_dir=str(output)),
        **loader_options,
    )
    result.update(
        {
            "execution": {
                "hostname": socket.gethostname(),
                "pid": os.getpid(),
                "python_executable": sys.executable,
                "backend": "musa",
                "model_parameter_device": str(next(model.parameters()).device),
                "model_parameter_dtype": str(next(model.parameters()).dtype),
            },
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torch_musa": torch_musa.__version__,
                "timm": timm.__version__,
                "torchvision": torchvision.__version__,
                "numpy": np.__version__,
                "pillow": PIL.__version__,
            },
            "gpu": {
                "name": torch.musa.get_device_name(args.device),
                "device": str(device),
                "visible_count": torch.musa.device_count(),
            },
            "settings": {
                "dtype": "float32",
                "execution_mode": "eager",
                "batch_size": args.batch_size,
                "workers": args.workers,
                "warmup_batches": args.warmup,
                "amp_enabled": False,
                "matmul_allow_tf32": bool(torch.backends.musa.matmul.allow_tf32),
                "mudnn_allow_tf32": bool(torch.backends.mudnn.allow_tf32),
                "cpu_threads": torch.get_num_threads(),
                "cpu_interop_threads": torch.get_num_interop_threads(),
            },
            "metrics": {
                "top1": "Highest-scoring class equals the canonical target ID",
                "top5": "Canonical target ID is present among the five highest-scoring classes",
                "ranking": "Descending logits; exact ties choose lower canonical class ID first",
            },
            "prediction_schema_version": 2,
        }
    )
    log(f"Host: {socket.gethostname()}; PID: {os.getpid()}; Python: {sys.executable}")
    log(
        f"GPU: {result['gpu']['name']} ({device}); FP32, eager, batch size {args.batch_size}"
    )
    with torch.inference_mode():
        if args.limit is not None:
            names, pixels = collator([dataset[0]])
            features = model(pixels.to(device=device, dtype=torch.float32))
            logits = 100.0 * F.normalize(features, dim=-1) @ classifier
            torch.musa.synchronize()
            if (
                logits.shape != (1, 1000)
                or logits.device != device
                or logits.dtype != torch.float32
                or not torch.isfinite(logits).all().item()
            ):
                raise RuntimeError("Single-image probe returned invalid logits")
            result["single_image_check"] = {
                "file_name": samples[names[0]][0],
                "top1_id": int(logits.argmax(dim=-1).item()),
            }
        if args.warmup:
            _, warm_pixels = collator(
                [dataset[i] for i in range(min(args.batch_size, len(dataset)))]
            )
            warm_pixels = warm_pixels.to(device=device, dtype=torch.float32)
            for _ in range(args.warmup):
                model(warm_pixels)
            torch.musa.synchronize()
            del warm_pixels
        forward_seconds = 0.0
        batches = 0
        started = time.perf_counter()
        fields = [
            "file_name",
            "target_id",
            "target_wnid",
            "target_label",
            "predicted_id",
            "predicted_wnid",
            "predicted_label",
            "score",
            "correct",
            "top5_ids",
            "top5_wnids",
            "top5_labels",
            "top5_scores",
            "top5_correct",
        ]
        with (output / "predictions.csv").open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for indices, pixels in loader:
                if tuple(pixels.shape[1:]) != (3, image_size, image_size):
                    raise RuntimeError(f"Unexpected input shape: {tuple(pixels.shape)}")
                pixels = pixels.to(device=device, dtype=torch.float32)
                torch.musa.synchronize()
                forward_start = time.perf_counter()
                features = model(pixels)
                torch.musa.synchronize()
                forward_seconds += time.perf_counter() - forward_start
                if features.shape != (len(indices), 512) or features.device != device:
                    raise RuntimeError("Invalid image embeddings")
                logits = 100.0 * F.normalize(features, dim=-1) @ classifier
                if (
                    logits.device != device
                    or logits.dtype != torch.float32
                    or tuple(logits.shape) != (len(indices), 1000)
                ):
                    raise RuntimeError(
                        f"Unexpected output device or shape: {logits.device}, {tuple(logits.shape)}"
                    )
                if batches == 0:
                    result["execution"].update(
                        input_device=str(pixels.device),
                        output_device=str(logits.device),
                        first_input_shape=list(pixels.shape),
                        first_output_shape=list(logits.shape),
                        image_embedding_shape=list(features.shape),
                    )
                cpu_logits = logits.float().cpu()
                if not torch.isfinite(cpu_logits).all().item():
                    raise RuntimeError(
                        f"Nonfinite logits for images {[samples[i][0] for i in indices]}"
                    )
                ranked_ids, ranked_scores = top5_predictions(cpu_logits)
                for index, top_ids, top_scores in zip(
                    indices, ranked_ids, ranked_scores
                ):
                    name, target = samples[index]
                    prediction, score = top_ids[0], top_scores[0]
                    correct = int(prediction == target)
                    top5_correct = int(target in top_ids)
                    writer.writerow(
                        [
                            name,
                            target,
                            synsets[target],
                            labels[target],
                            prediction,
                            synsets[prediction],
                            labels[prediction],
                            score,
                            correct,
                            json.dumps(top_ids),
                            json.dumps([synsets[i] for i in top_ids]),
                            json.dumps(
                                [labels[i] for i in top_ids], ensure_ascii=False
                            ),
                            json.dumps(top_scores),
                            top5_correct,
                        ]
                    )
                    result["evaluated_count"] += 1
                    result["correct_count"] += correct
                    result["top5_correct_count"] += top5_correct
                stream.flush()
                batches += 1
                if batches % args.progress_every == 0 or result[
                    "evaluated_count"
                ] == len(samples):
                    elapsed = time.perf_counter() - started
                    count = result["evaluated_count"]
                    eta = elapsed / count * (len(samples) - count)
                    log(
                        f"Progress {count}/{len(samples)}; top1_so_far={100 * result['correct_count'] / count:.3f}%; top5_so_far={100 * result['top5_correct_count'] / count:.3f}%; elapsed={elapsed:.1f}s; ETA={eta:.1f}s"
                    )
                del pixels, logits
        elapsed = time.perf_counter() - started
    if result["evaluated_count"] != len(samples):
        raise RuntimeError("Evaluation ended without processing every selected image")
    worker_records = [
        json.loads((output / "worker_threads" / f"worker_{i}.json").read_text())
        for i in range(args.workers)
    ]
    for i, record in enumerate(worker_records):
        if (
            record["worker_id"],
            record["cpu_threads"],
            record["cpu_interop_threads"],
        ) != (i, 1, 1):
            raise RuntimeError(
                "Actual DataLoader worker thread settings differ from 1/1"
            )
    result["settings"]["worker_thread_records"] = worker_records
    count = result["evaluated_count"]
    result.update(
        {
            "status": "completed",
            "top1_accuracy_percent": 100 * result["correct_count"] / count,
            "top5_accuracy_percent": 100 * result["top5_correct_count"] / count,
            "timing": {
                "forward_seconds": forward_seconds,
                "forward_ms_per_image": 1000 * forward_seconds / count,
                "mean_forward_ms_per_image": 1000 * forward_seconds / count,
                "measured_batches": batches,
                "timed_images": count,
                "unit": "ms/image",
                "averaging": "Total measured forward seconds * 1000 / evaluated image count; includes the final partial batch, excludes warmup.",
                "forward_scope": "Reparameterized timm image encoder only; synchronized immediately before/after image forward. Excludes text classifier construction, feature normalization, image-text similarity, input transfer, decode, preprocessing, ranking and writes. First batch included, no extra warmup, matching MLU590.",
            },
        }
    )
    publish_score_bundle(output, result, samples, labels, publish)
    (output / "inference_output.json").write_text(
        json.dumps(
            {
                "state": "completed",
                "task": "classification",
                "bundles": ["standardized_classification"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(
        f"Completed: Top-1={result['top1_accuracy_percent']:.4f}%; Top-5={result['top5_accuracy_percent']:.4f}%; mean_forward={result['timing']['forward_ms_per_image']:.4f} ms/image"
    )


def main():
    args = parse_args()
    output = args.output_dir or MODEL_ROOT / "result" / "run_001"
    output = output.resolve()
    if not output.is_relative_to((MODEL_ROOT / "result").resolve()):
        raise ValueError("Output must be inside this model's result directory")
    output.mkdir(parents=True, exist_ok=False)
    (output / "evaluator_source.py").write_bytes(Path(__file__).read_bytes())
    result = {
        "status": "running",
        "started_at": now(),
        "evaluated_count": 0,
        "correct_count": 0,
        "top1_accuracy_percent": None,
        "top5_correct_count": 0,
        "top5_accuracy_percent": None,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "output_dir": str(output),
        "failure_policy": "Stop on any invalid input, decode error or runtime failure; never silently skip images.",
    }
    code = 0
    with (output / "run.log").open("x", encoding="utf-8") as stream:

        def log(message):
            line = f"[{now()}] {message}"
            print(line, flush=True)
            stream.write(line + "\n")
            stream.flush()

        log(f"Output directory: {output}")
        try:
            evaluate(args, result, log, output)
        except (Exception, KeyboardInterrupt) as exc:
            code = 1
            result["status"] = "failed"
            result["top1_accuracy_percent"] = None
            result["top5_accuracy_percent"] = None
            result["error"] = f"{type(exc).__name__}: {exc}"
            log(traceback.format_exc())
        finally:
            result["finished_at"] = now()
            (output / "summary.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            log(f"Summary: {output / 'summary.json'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
