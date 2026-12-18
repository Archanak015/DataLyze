const fs = require("fs");
const path = require("path");
const bcrypt = require("bcrypt");
const mongoose = require("mongoose");
const User = require("../models/User");

const DATA_DIR = path.join(__dirname, "..", "..", "data");
const USERS_FILE = path.join(DATA_DIR, "users.json");

// Ensure data directory exists
if (!fs.existsSync(DATA_DIR)) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}

// Initialize local users store with demo account
function getLocalUsers() {
  try {
    if (!fs.existsSync(USERS_FILE)) {
      const defaultHash = bcrypt.hashSync("password123", 10);
      const initialUsers = [
        {
          id: "demo-user-001",
          name: "Demo Analyst",
          email: "demo@datalyze.ai",
          password: defaultHash,
          createdAt: new Date().toISOString()
        }
      ];
      fs.writeFileSync(USERS_FILE, JSON.stringify(initialUsers, null, 2), "utf8");
      return initialUsers;
    }
    const raw = fs.readFileSync(USERS_FILE, "utf8");
    return JSON.parse(raw);
  } catch (err) {
    console.error("Error reading local users file:", err);
    return [];
  }
}

function saveLocalUsers(users) {
  try {
    fs.writeFileSync(USERS_FILE, JSON.stringify(users, null, 2), "utf8");
  } catch (err) {
    console.error("Error writing local users file:", err);
  }
}

// Helper to check if MongoDB is active and ready
function isMongoActive() {
  return mongoose.connection.readyState === 1;
}

// Find user by email
async function findByEmail(email) {
  const normalizedEmail = email.toLowerCase().trim();

  if (isMongoActive()) {
    try {
      const user = await User.findOne({ email: normalizedEmail }).maxTimeMS(2000);
      if (user) {
        return {
          id: user._id.toString(),
          name: user.name,
          email: user.email,
          password: user.password,
          source: "mongodb"
        };
      }
    } catch (err) {
      console.warn("MongoDB findByEmail error, falling back to local store:", err.message);
    }
  }

  // Fallback to local users store
  const localUsers = getLocalUsers();
  const found = localUsers.find((u) => u.email.toLowerCase() === normalizedEmail);
  if (found) {
    return { ...found, source: "local" };
  }
  return null;
}

// Find user by ID
async function findById(id) {
  if (isMongoActive() && mongoose.Types.ObjectId.isValid(id)) {
    try {
      const user = await User.findById(id).select("-password").maxTimeMS(2000);
      if (user) {
        return {
          id: user._id.toString(),
          name: user.name,
          email: user.email,
          source: "mongodb"
        };
      }
    } catch (err) {
      console.warn("MongoDB findById error, falling back to local store:", err.message);
    }
  }

  const localUsers = getLocalUsers();
  const found = localUsers.find((u) => u.id === id);
  if (found) {
    return {
      id: found.id,
      name: found.name,
      email: found.email,
      source: "local"
    };
  }
  return null;
}

// Create new user
async function createUser({ name, email, password }) {
  const normalizedEmail = email.toLowerCase().trim();
  const hashedPassword = await bcrypt.hash(password, 10);

  if (isMongoActive()) {
    try {
      const user = await User.create({
        name,
        email: normalizedEmail,
        password: hashedPassword
      });
      return {
        id: user._id.toString(),
        name: user.name,
        email: user.email,
        source: "mongodb"
      };
    } catch (err) {
      console.warn("MongoDB createUser failed, writing to local store:", err.message);
    }
  }

  // Save to local store
  const localUsers = getLocalUsers();
  const newUser = {
    id: "user-" + Date.now() + "-" + Math.random().toString(36).substring(2, 7),
    name,
    email: normalizedEmail,
    password: hashedPassword,
    createdAt: new Date().toISOString()
  };
  localUsers.push(newUser);
  saveLocalUsers(localUsers);

  return {
    id: newUser.id,
    name: newUser.name,
    email: newUser.email,
    source: "local"
  };
}

module.exports = {
  findByEmail,
  findById,
  createUser,
  isMongoActive,
  getLocalUsers
};
