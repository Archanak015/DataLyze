const express = require("express");
const {
    registerUser,
    loginUser,
    demoUserLogin
} = require("../controllers/authController");
const userService = require("../services/userService");
const protect = require("../middleware/authMiddleware");

const router = express.Router();

router.post("/register", registerUser);
router.post("/login", loginUser);
router.post("/demo", demoUserLogin);

/* Protected user endpoint */
router.get("/me", protect, async (req, res) => {
    try {
        const user = await userService.findById(req.user.userId);

        if (!user) {
            return res.status(404).json({
                success: false,
                message: "User not found."
            });
        }

        return res.json({
            success: true,
            user: {
                id: user.id,
                name: user.name,
                email: user.email
            }
        });

    } catch (error) {
        console.error("Get user error:", error);

        return res.status(500).json({
            success: false,
            message: "Unable to retrieve user."
        });
    }
});

module.exports = router;