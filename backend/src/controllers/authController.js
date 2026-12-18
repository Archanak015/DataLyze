const bcrypt = require("bcrypt");
const jwt = require("jsonwebtoken");
const userService = require("../services/userService");
const { getJwtSecret } = require("../config/env");

/* =========================================================
   REGISTER USER
========================================================= */
const registerUser = async (req, res) => {
    try {
        const { name, email, password } = req.body;

        if (!name || !email || !password) {
            return res.status(400).json({
                success: false,
                message: "Name, email and password are required."
            });
        }

        if (password.length < 6) {
            return res.status(400).json({
                success: false,
                message: "Password must contain at least 6 characters."
            });
        }

        const existingUser = await userService.findByEmail(email);

        if (existingUser) {
            return res.status(409).json({
                success: false,
                message: "An account with this email already exists. Please login."
            });
        }

        const user = await userService.createUser({
            name: name.trim(),
            email: email.toLowerCase().trim(),
            password
        });

        // Also generate a token immediately so frontend can auto-login if desired
        const token = jwt.sign(
            {
                userId: user.id,
                email: user.email
            },
            getJwtSecret(),
            { expiresIn: "7d" }
        );

        return res.status(201).json({
            success: true,
            message: "Registration successful.",
            token,
            user: {
                id: user.id,
                name: user.name,
                email: user.email
            }
        });

    } catch (error) {
        console.error("Registration error:", error);

        return res.status(500).json({
            success: false,
            message: error.message || "Registration failed."
        });
    }
};

/* =========================================================
   LOGIN USER
========================================================= */
const loginUser = async (req, res) => {
    try {
        const { email, password } = req.body;

        if (!email || !password) {
            return res.status(400).json({
                success: false,
                message: "Email and password are required."
            });
        }

        const user = await userService.findByEmail(email);

        if (!user) {
            return res.status(401).json({
                success: false,
                message: "Invalid email or password."
            });
        }

        const passwordMatch = await bcrypt.compare(
            password,
            user.password
        );

        if (!passwordMatch) {
            return res.status(401).json({
                success: false,
                message: "Invalid email or password."
            });
        }

        const token = jwt.sign(
            {
                userId: user.id,
                email: user.email
            },
            getJwtSecret(),
            { expiresIn: "7d" }
        );

        return res.status(200).json({
            success: true,
            message: "Login successful.",
            token,
            user: {
                id: user.id,
                name: user.name,
                email: user.email
            }
        });

    } catch (error) {
        console.error("Login error:", error);

        return res.status(500).json({
            success: false,
            message: error.message || "Login failed."
        });
    }
};

/* =========================================================
   DEMO USER LOGIN (1-CLICK INSTANT ACCESS)
========================================================= */
const demoUserLogin = async (req, res) => {
    try {
        let demoUser = await userService.findByEmail("demo@datalyze.ai");
        if (!demoUser) {
            demoUser = await userService.createUser({
                name: "Demo Analyst",
                email: "demo@datalyze.ai",
                password: "password123"
            });
        }

        const token = jwt.sign(
            {
                userId: demoUser.id,
                email: demoUser.email
            },
            getJwtSecret(),
            { expiresIn: "7d" }
        );

        return res.status(200).json({
            success: true,
            message: "Welcome to DataLyze Demo!",
            token,
            user: {
                id: demoUser.id,
                name: demoUser.name,
                email: demoUser.email
            }
        });
    } catch (error) {
        console.error("Demo login error:", error);
        return res.status(500).json({
            success: false,
            message: "Failed to create demo session."
        });
    }
};

module.exports = {
    registerUser,
    loginUser,
    demoUserLogin
};